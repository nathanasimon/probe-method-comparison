"""Code benchmark loading, code extraction, and sandboxed execution.

Supports HumanEval (164 problems) and MBPP (378 problems) via evalplus.
"""

import os
import re
import subprocess
import tempfile
import time


def load_humaneval(shard_id=None, n_shards=None):
    """Load HumanEval+ problems.

    Returns list of dicts: {id, prompt, entry_point, test_code, canonical_solution}
    """
    from evalplus.data import get_human_eval_plus
    raw = get_human_eval_plus()
    items = []
    for task_id in sorted(raw.keys()):
        d = raw[task_id]
        items.append({
            "id": task_id,
            "prompt": d["prompt"],
            "entry_point": d["entry_point"],
            "test_code": d["test"],
            "canonical_solution": d["canonical_solution"],
            "benchmark": "humaneval",
        })
    if shard_id is not None and n_shards is not None:
        items = items[shard_id::n_shards]
    return items


def load_mbpp(shard_id=None, n_shards=None):
    """Load MBPP+ problems.

    Returns list of dicts: {id, prompt, entry_point, test_code, canonical_solution}
    """
    from evalplus.data import get_mbpp_plus
    raw = get_mbpp_plus()
    items = []
    for task_id in sorted(raw.keys()):
        d = raw[task_id]
        items.append({
            "id": task_id,
            "prompt": d["prompt"],
            "entry_point": d["entry_point"],
            "test_code": d["assertion"],
            "canonical_solution": d["canonical_solution"],
            "benchmark": "mbpp",
        })
    if shard_id is not None and n_shards is not None:
        items = items[shard_id::n_shards]
    return items


def extract_code(response, entry_point, benchmark="humaneval"):
    """Extract Python code from model response.

    For HumanEval: extracts function body to append to the prompt (which has the signature).
    For MBPP: extracts complete function definition.

    Returns extracted code string, or None if extraction failed.
    """
    # Try markdown code blocks first
    blocks = re.findall(r'```(?:python)?\s*\n(.*?)```', response, re.DOTALL)
    if blocks:
        code = blocks[0].strip()
    else:
        # No code blocks — use the raw response, stripping common preamble
        code = response.strip()
        # Remove leading explanation lines (non-code)
        lines = code.split('\n')
        code_start = 0
        for i, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith(('def ', 'import ', 'from ', 'class ')) or \
               (stripped and stripped[0] in ' \t' and i > 0):
                code_start = i
                break
            if stripped.startswith(('def ', 'import ', 'from ')):
                code_start = i
                break
        code = '\n'.join(lines[code_start:])

    if not code:
        return None

    if benchmark == "humaneval":
        # HumanEval: the prompt already has the function signature.
        # The model should return the function body.
        # If the model returned a full function def, extract just the body.
        if re.match(r'\s*def\s+' + re.escape(entry_point), code):
            # Model returned full function — extract body after the def line
            lines = code.split('\n')
            body_start = None
            for i, line in enumerate(lines):
                if line.strip().startswith('def ') and entry_point in line:
                    body_start = i + 1
                    break
            if body_start is not None:
                # Find the body (indented lines after def)
                body_lines = []
                for line in lines[body_start:]:
                    if line.strip() == '' or line[0] in ' \t':
                        body_lines.append(line)
                    elif line.strip().startswith(('def ', 'class ', '#')) and body_lines:
                        break
                    else:
                        body_lines.append(line)
                code = '\n'.join(body_lines)
        return code
    else:
        # MBPP: need complete function
        return code


def build_test_program(code, problem):
    """Build a complete runnable program: generated code + test assertions.

    Returns the full program as a string.
    """
    benchmark = problem["benchmark"]

    if benchmark == "humaneval":
        # Combine: prompt (with signature) + generated body + test check
        program = problem["prompt"] + code + "\n\n" + problem["test_code"]
        # The test_code has check(candidate) — need to call it with the entry point
        program += f"\ncheck({problem['entry_point']})\n"
    else:
        # MBPP: code should be a complete function, tests are standalone assertions
        program = code + "\n\n" + problem["test_code"] + "\n"

    return program


def execute_code(program, timeout_sec=10):
    """Execute a Python program in a sandboxed subprocess.

    Returns dict with:
        passed: bool
        error_type: str or None
        error_message: str or None (truncated to 500 chars)
        execution_time_ms: float
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(program)
        tmpfile = f.name

    start = time.time()
    try:
        result = subprocess.run(
            ["python3", tmpfile],
            capture_output=True, text=True,
            timeout=timeout_sec,
        )
        elapsed_ms = (time.time() - start) * 1000

        if result.returncode == 0:
            return {
                "passed": True,
                "error_type": None,
                "error_message": None,
                "execution_time_ms": round(elapsed_ms, 1),
            }

        stderr = result.stderr.strip()
        # Extract error type from last matching line (most specific)
        error_type = "UnknownError"
        for line in reversed(stderr.split('\n')):
            match = re.match(r'^(\w*(?:Error|Exception))', line)
            if match:
                error_type = match.group(1)
                break

        return {
            "passed": False,
            "error_type": error_type,
            "error_message": stderr[-500:] if len(stderr) > 500 else stderr,
            "execution_time_ms": round(elapsed_ms, 1),
        }

    except subprocess.TimeoutExpired:
        elapsed_ms = (time.time() - start) * 1000
        return {
            "passed": False,
            "error_type": "TimeoutError",
            "error_message": f"Execution timed out after {timeout_sec}s",
            "execution_time_ms": round(elapsed_ms, 1),
        }
    finally:
        os.unlink(tmpfile)


def run_code_with_tests(code, problem, timeout_sec=10):
    """Extract code, build test program, execute, return results."""
    if code is None:
        return {
            "passed": False,
            "error_type": "ExtractionError",
            "error_message": "Failed to extract code from response",
            "execution_time_ms": 0,
        }

    program = build_test_program(code, problem)
    return execute_code(program, timeout_sec=timeout_sec)
