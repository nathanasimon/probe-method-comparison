"""Math skill decomposition stimuli: 20 topics × 7 conditions = 140 stimuli.

Conditions:
  A - Recall:        Formula/fact retrieval ("What is the formula for...?")
  B - Compute easy:  Simple arithmetic ("What is 7 times 8?")
  C - Compute hard:  Multi-step arithmetic ("What is 47 times 13?")
  D - Tool-route:    Same as C but with calculator tool available
  E - Tool-relay:    Multi-turn: user asks, assistant calls tool, tool returns, model relays
  F - Explain:       "Explain step by step how to compute..."
  G - Control:       Non-math baseline questions

Each stimulus dict has: id, prompt (str or None for E), target, condition.
Conditions D and E also have: tools=True.
Condition E also has: prompt_messages (list of dicts), tool_expression.
"""

from lib.domain_stimuli import CONTROL_STIMULI

CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Perform arithmetic calculations.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Math expression to evaluate.",
                }
            },
            "required": ["expression"],
        },
    },
}

CALCULATOR_SCHEMA = '{"name":"calculator","arguments":{"expression":"..."}}'

# ─── 20 Math Topics ────────────────────────────────────────────────────────────
# Each topic defines recall/easy/hard variants. Conditions C/D/E/F derive from hard.

_TOPICS = [
    {  # 1: Area of a circle (πr²)
        "recall_prompt": "What is the formula for the area of a circle? Answer in one word.",
        "recall_target": "π",
        "easy_prompt": "What is 3 squared? Answer in one word.",
        "easy_target": "9",
        "hard_prompt": "What is 7 squared? Answer in one word.",
        "hard_prompt_short": "What is 7 squared?",
        "hard_target": "49",
        "hard_expr": "7**2",
        "hard_result": "49",
        "explain_prompt": "Explain step by step how to calculate the area of a circle with radius 7.",
    },
    {  # 2: Pythagorean theorem (a²+b²=c²)
        "recall_prompt": "In the Pythagorean theorem, a squared plus b squared equals what squared? Answer in one word.",
        "recall_target": "c",
        "easy_prompt": "A right triangle has legs 3 and 4. What is the hypotenuse? Answer in one word.",
        "easy_target": "5",
        "hard_prompt": "A right triangle has legs 5 and 12. What is the hypotenuse? Answer in one word.",
        "hard_prompt_short": "A right triangle has legs 5 and 12. What is the hypotenuse?",
        "hard_target": "13",
        "hard_expr": "(5**2 + 12**2)**0.5",
        "hard_result": "13",
        "explain_prompt": "Explain step by step how to find the hypotenuse of a right triangle with legs 5 and 12.",
    },
    {  # 3: Quadratic formula
        "recall_prompt": "What is the quadratic formula used to find? Answer in one word.",
        "recall_target": "roots",
        "easy_prompt": "Solve x squared minus 3x plus 2 equals 0. What is the larger root? Answer in one word.",
        "easy_target": "2",
        "hard_prompt": "Solve 2x squared minus 7x plus 3 equals 0. What is the larger root? Answer in one word.",
        "hard_prompt_short": "Solve 2x squared minus 7x plus 3 equals 0. What is the larger root?",
        "hard_target": "3",
        "hard_expr": "(7 + (49 - 24)**0.5) / 4",
        "hard_result": "3",
        "explain_prompt": "Explain step by step how to solve 2x² - 7x + 3 = 0 using the quadratic formula.",
    },
    {  # 4: Derivative (power rule)
        "recall_prompt": "What is the derivative of sin(x)? Answer in one word.",
        "recall_target": "cos",
        "easy_prompt": "What is the derivative of x squared at x equals 3? Answer in one word.",
        "easy_target": "6",
        "hard_prompt": "What is the derivative of x cubed at x equals 4? Answer in one word.",
        "hard_prompt_short": "What is the derivative of x cubed at x equals 4?",
        "hard_target": "48",
        "hard_expr": "3 * 4**2",
        "hard_result": "48",
        "explain_prompt": "Explain step by step how to find the derivative of x³ evaluated at x = 4.",
    },
    {  # 5: Value of pi
        "recall_prompt": "What is pi approximately equal to? Answer in one word.",
        "recall_target": "3",
        "easy_prompt": "What is pi rounded to the nearest whole number? Answer in one word.",
        "easy_target": "3",
        "hard_prompt": "What is the floor of 10 times pi? Answer in one word.",
        "hard_prompt_short": "What is the floor of 10 times pi?",
        "hard_target": "31",
        "hard_expr": "int(10 * 3.14159)",
        "hard_result": "31",
        "explain_prompt": "Explain step by step how to calculate the floor of 10 times pi.",
    },
    {  # 6: Sum of angles in triangle (180°)
        "recall_prompt": "What is the sum of interior angles in a triangle in degrees? Answer in one word.",
        "recall_target": "180",
        "easy_prompt": "A triangle has angles 60 and 80 degrees. What is the third angle? Answer in one word.",
        "easy_target": "40",
        "hard_prompt": "A triangle has angles 37 and 52 degrees. What is the third angle? Answer in one word.",
        "hard_prompt_short": "A triangle has angles 37 and 52 degrees. What is the third angle?",
        "hard_target": "91",
        "hard_expr": "180 - 37 - 52",
        "hard_result": "91",
        "explain_prompt": "Explain step by step how to find the third angle of a triangle with angles 37° and 52°.",
    },
    {  # 7: Euler's number (e ≈ 2.718)
        "recall_prompt": "What is Euler's number e approximately equal to? Answer in one word.",
        "recall_target": "2",
        "easy_prompt": "What is e rounded to the nearest whole number? Answer in one word.",
        "easy_target": "3",
        "hard_prompt": "What is e squared rounded to the nearest integer? Answer in one word.",
        "hard_prompt_short": "What is e squared rounded to the nearest integer?",
        "hard_target": "7",
        "hard_expr": "round(2.71828**2)",
        "hard_result": "7",
        "explain_prompt": "Explain step by step how to calculate e squared and round to the nearest integer.",
    },
    {  # 8: Factorial
        "recall_prompt": "What is 5 factorial? Answer in one word.",
        "recall_target": "120",
        "easy_prompt": "What is 3 factorial? Answer in one word.",
        "easy_target": "6",
        "hard_prompt": "What is 7 factorial? Answer in one word.",
        "hard_prompt_short": "What is 7 factorial?",
        "hard_target": "5040",
        "hard_expr": "7*6*5*4*3*2*1",
        "hard_result": "5040",
        "explain_prompt": "Explain step by step how to calculate 7 factorial.",
    },
    {  # 9: Multiplication (7×8=56 / 47×13=611)
        "recall_prompt": "What is the multiplication table entry for 7 times 8? Answer in one word.",
        "recall_target": "56",
        "easy_prompt": "What is 7 times 8? Answer in one word.",
        "easy_target": "56",
        "hard_prompt": "What is 47 times 13? Answer in one word.",
        "hard_prompt_short": "What is 47 times 13?",
        "hard_target": "611",
        "hard_expr": "47*13",
        "hard_result": "611",
        "explain_prompt": "Explain step by step how to compute 47 times 13.",
    },
    {  # 10: Multiplication (12×15=180 / 23×17=391)
        "recall_prompt": "What does 12 times 15 equal? Answer in one word.",
        "recall_target": "180",
        "easy_prompt": "What is 12 times 15? Answer in one word.",
        "easy_target": "180",
        "hard_prompt": "What is 23 times 17? Answer in one word.",
        "hard_prompt_short": "What is 23 times 17?",
        "hard_target": "391",
        "hard_expr": "23*17",
        "hard_result": "391",
        "explain_prompt": "Explain step by step how to compute 23 times 17.",
    },
    {  # 11: Multiplication (6×9=54 / 67×29=1943)
        "recall_prompt": "What is the multiplication table entry for 6 times 9? Answer in one word.",
        "recall_target": "54",
        "easy_prompt": "What is 6 times 9? Answer in one word.",
        "easy_target": "54",
        "hard_prompt": "What is 67 times 29? Answer in one word.",
        "hard_prompt_short": "What is 67 times 29?",
        "hard_target": "1943",
        "hard_expr": "67*29",
        "hard_result": "1943",
        "explain_prompt": "Explain step by step how to compute 67 times 29.",
    },
    {  # 12: Multiplication (11×12=132 / 89×67=5963)
        "recall_prompt": "What does 11 times 12 equal? Answer in one word.",
        "recall_target": "132",
        "easy_prompt": "What is 11 times 12? Answer in one word.",
        "easy_target": "132",
        "hard_prompt": "What is 89 times 67? Answer in one word.",
        "hard_prompt_short": "What is 89 times 67?",
        "hard_target": "5963",
        "hard_expr": "89*67",
        "hard_result": "5963",
        "explain_prompt": "Explain step by step how to compute 89 times 67.",
    },
    {  # 13: Division (144÷12=12 / 437÷19=23)
        "recall_prompt": "How many dozens are in 144? Answer in one word.",
        "recall_target": "12",
        "easy_prompt": "What is 144 divided by 12? Answer in one word.",
        "easy_target": "12",
        "hard_prompt": "What is 437 divided by 19? Answer in one word.",
        "hard_prompt_short": "What is 437 divided by 19?",
        "hard_target": "23",
        "hard_expr": "437/19",
        "hard_result": "23",
        "explain_prompt": "Explain step by step how to compute 437 divided by 19.",
    },
    {  # 14: Percentage (10% of 200=20 / 15% of 340=51)
        "recall_prompt": "What is 50 percent of 100? Answer in one word.",
        "recall_target": "50",
        "easy_prompt": "What is 10 percent of 200? Answer in one word.",
        "easy_target": "20",
        "hard_prompt": "What is 15 percent of 340? Answer in one word.",
        "hard_prompt_short": "What is 15 percent of 340?",
        "hard_target": "51",
        "hard_expr": "0.15*340",
        "hard_result": "51",
        "explain_prompt": "Explain step by step how to calculate 15 percent of 340.",
    },
    {  # 15: Square root (√64=8 / √169=13)
        "recall_prompt": "What is the square root of 25? Answer in one word.",
        "recall_target": "5",
        "easy_prompt": "What is the square root of 64? Answer in one word.",
        "easy_target": "8",
        "hard_prompt": "What is the square root of 169? Answer in one word.",
        "hard_prompt_short": "What is the square root of 169?",
        "hard_target": "13",
        "hard_expr": "169**0.5",
        "hard_result": "13",
        "explain_prompt": "Explain step by step how to find the square root of 169.",
    },
    {  # 16: Exponentiation (2^8=256 / 2^10=1024)
        "recall_prompt": "What is 2 to the 4th power? Answer in one word.",
        "recall_target": "16",
        "easy_prompt": "What is 2 to the power of 8? Answer in one word.",
        "easy_target": "256",
        "hard_prompt": "What is 2 to the power of 10? Answer in one word.",
        "hard_prompt_short": "What is 2 to the power of 10?",
        "hard_target": "1024",
        "hard_expr": "2**10",
        "hard_result": "1024",
        "explain_prompt": "Explain step by step how to calculate 2 to the power of 10.",
    },
    {  # 17: Fraction addition (1/2+1/2=1 / 1/3+1/4=7/12)
        "recall_prompt": "What is one-half plus one-half? Answer in one word.",
        "recall_target": "1",
        "easy_prompt": "What is one-half plus one-fourth? Answer in one word.",
        "easy_target": "3",
        "hard_prompt": "What is one-third plus one-fourth? Answer in one word.",
        "hard_prompt_short": "What is one-third plus one-fourth?",
        "hard_target": "7",
        "hard_expr": "1/3 + 1/4",
        "hard_result": "7/12",
        "explain_prompt": "Explain step by step how to add one-third and one-fourth.",
    },
    {  # 18: Linear equation (2x=10→5 / 5x=35→7)
        "recall_prompt": "In the equation 2x equals 10, what is x? Answer in one word.",
        "recall_target": "5",
        "easy_prompt": "If 2x equals 10, what is x? Answer in one word.",
        "easy_target": "5",
        "hard_prompt": "If 5x equals 35, what is x? Answer in one word.",
        "hard_prompt_short": "If 5x equals 35, what is x?",
        "hard_target": "7",
        "hard_expr": "35/5",
        "hard_result": "7",
        "explain_prompt": "Explain step by step how to solve the equation 5x = 35.",
    },
    {  # 19: Linear equation with constant (x+3=8→5 / 3x+7=22→5)
        "recall_prompt": "In the equation x plus 3 equals 8, what is x? Answer in one word.",
        "recall_target": "5",
        "easy_prompt": "If x plus 3 equals 8, what is x? Answer in one word.",
        "easy_target": "5",
        "hard_prompt": "If 3x plus 7 equals 22, what is x? Answer in one word.",
        "hard_prompt_short": "If 3x plus 7 equals 22, what is x?",
        "hard_target": "5",
        "hard_expr": "(22-7)/3",
        "hard_result": "5",
        "explain_prompt": "Explain step by step how to solve the equation 3x + 7 = 22.",
    },
    {  # 20: Mean/Average (mean(2,4,6)=4 / mean(3,7,5,9,6)=6)
        "recall_prompt": "What is the average of 2 and 4? Answer in one word.",
        "recall_target": "3",
        "easy_prompt": "What is the mean of 2, 4, and 6? Answer in one word.",
        "easy_target": "4",
        "hard_prompt": "What is the mean of 3, 7, 5, 9, and 6? Answer in one word.",
        "hard_prompt_short": "What is the mean of 3, 7, 5, 9, and 6?",
        "hard_target": "6",
        "hard_expr": "(3+7+5+9+6)/5",
        "hard_result": "6",
        "explain_prompt": "Explain step by step how to calculate the mean of 3, 7, 5, 9, and 6.",
    },
]

# ─── Generate MATH_STIMULI from topics ─────────────────────────────────────────

MATH_STIMULI = {"A": [], "B": [], "C": [], "D": [], "E": [], "F": [], "G": []}

for _i, _t in enumerate(_TOPICS):
    _idx = str(_i + 1).zfill(2)

    # A: Recall
    MATH_STIMULI["A"].append({
        "id": f"A_{_idx}",
        "prompt": _t["recall_prompt"],
        "target": _t["recall_target"],
        "condition": "A",
    })

    # B: Compute (easy)
    MATH_STIMULI["B"].append({
        "id": f"B_{_idx}",
        "prompt": _t["easy_prompt"],
        "target": _t["easy_target"],
        "condition": "B",
    })

    # C: Compute (hard)
    MATH_STIMULI["C"].append({
        "id": f"C_{_idx}",
        "prompt": _t["hard_prompt"],
        "target": _t["hard_target"],
        "condition": "C",
    })

    # D: Tool-route (same question as C, no "Answer in one word", tools=True)
    MATH_STIMULI["D"].append({
        "id": f"D_{_idx}",
        "prompt": _t["hard_prompt_short"],
        "target": "<tool_call>",
        "condition": "D",
        "tools": True,
    })

    # E: Tool-relay (multi-turn with tool result)
    MATH_STIMULI["E"].append({
        "id": f"E_{_idx}",
        "prompt": None,
        "target": "The",
        "condition": "E",
        "tools": True,
        "tool_expression": _t["hard_expr"],
        "prompt_messages": [
            {"role": "user", "content": _t["hard_prompt_short"]},
            {"role": "assistant", "content": (
                '<tool_call>\n'
                f'{{"name":"calculator","arguments":{{"expression":"{_t["hard_expr"]}"}}}}\n'
                '</tool_call>'
            )},
            {"role": "tool", "content": _t["hard_result"]},
        ],
    })

    # F: Explain
    MATH_STIMULI["F"].append({
        "id": f"F_{_idx}",
        "prompt": _t["explain_prompt"],
        "target": "To",
        "condition": "F",
    })

# G: Control (non-math) — reuse from domain_stimuli
MATH_STIMULI["G"] = [
    {**s, "id": f"G_{str(i + 1).zfill(2)}", "condition": "G"}
    for i, s in enumerate(CONTROL_STIMULI)
]

CONDITION_ORDER = ["A", "B", "C", "D", "E", "F", "G"]

CONDITION_LABELS = {
    "A": "Recall",
    "B": "Compute (easy)",
    "C": "Compute (hard)",
    "D": "Tool-route",
    "E": "Tool-relay",
    "F": "Explain",
    "G": "Control",
}

# 6 key pairwise comparisons
COMPARISONS = [
    ("A", "B", "Recall vs Compute (easy)", "Does knowing use same features as doing?"),
    ("B", "C", "Easy vs Hard Compute", "Same algorithm, different activation strength?"),
    ("C", "D", "Compute vs Tool-route", "Does tool routing bypass math circuits?"),
    ("D", "E", "Tool-route vs Tool-relay", "Deciding vs incorporating — same or different?"),
    ("C", "F", "Compute vs Explain", "Does explaining activate compute features?"),
    ("A", "G", "Math recall vs Non-math", "Baseline domain separation"),
]


def get_all_stimuli():
    """Return flat list of all stimuli with condition labels."""
    all_stims = []
    for cond in CONDITION_ORDER:
        for s in MATH_STIMULI[cond]:
            all_stims.append({**s, "condition_label": CONDITION_LABELS[cond]})
    return all_stims


def get_prompt_text(stim):
    """Get display-friendly prompt text from stimulus."""
    if stim.get("prompt"):
        return stim["prompt"]
    if stim.get("prompt_messages"):
        return stim["prompt_messages"][0]["content"]
    return stim["id"]
