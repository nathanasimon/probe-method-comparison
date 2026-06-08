"""Five pure-Python tool implementations for the tool-use circuit experiment.

Each tool is a simple function with no external dependencies beyond stdlib.
Each also has a schema for prompt formatting.
"""

import math
import re
from datetime import datetime, timedelta


# =============================================================================
# Tool 1: Calculator
# =============================================================================

def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    safe_ns = {
        "__builtins__": {},
        "abs": abs, "round": round, "int": int, "float": float,
        "min": min, "max": max, "sum": sum, "pow": pow,
        "math": math, "pi": math.pi, "e": math.e,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "asin": math.asin, "acos": math.acos, "atan": math.atan,
        "sqrt": math.sqrt, "log": math.log, "log2": math.log2, "log10": math.log10,
        "exp": math.exp, "factorial": math.factorial,
        "radians": math.radians, "degrees": math.degrees,
        "ceil": math.ceil, "floor": math.floor,
    }
    expr = expression.replace("^", "**").replace("×", "*").replace("÷", "/")
    expr = expr.replace("√", "sqrt")
    try:
        result = eval(expr, safe_ns)
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def calculator_schema():
    return {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression. Supports arithmetic, trigonometry, logarithms, and other math operations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to evaluate, e.g. '2+2', 'sqrt(144)', 'sin(radians(45))'"
                    }
                },
                "required": ["expression"]
            }
        }
    }


# =============================================================================
# Tool 2: Dictionary
# =============================================================================

WORD_DEFINITIONS = {
    # Trivial
    "cat": "A small domesticated carnivorous mammal with soft fur, a short snout, and retractable claws.",
    "house": "A building for human habitation, especially one that consists of a ground floor and one or more upper storeys.",
    "water": "A colorless, transparent, odorless liquid that forms the seas, lakes, rivers, and rain.",
    "run": "To move at a speed faster than a walk, never having both feet on the ground at the same time.",
    "happy": "Feeling or showing pleasure or contentment.",
    "book": "A written or printed work consisting of pages glued or sewn together along one side and bound in covers.",
    "eat": "To put food into the mouth and chew and swallow it.",
    "sun": "The star around which the earth orbits, the source of light and warmth for Earth.",
    "tree": "A woody perennial plant, typically having a single stem or trunk growing to a considerable height.",
    "blue": "Of a color intermediate between green and violet, as of the sky or sea on a sunny day.",
    # Easy
    "ephemeral": "Lasting for a very short time; transitory.",
    "ubiquitous": "Present, appearing, or found everywhere.",
    "pragmatic": "Dealing with things sensibly and realistically in a way that is based on practical considerations.",
    "eloquent": "Fluent or persuasive in speaking or writing.",
    "benevolent": "Well-meaning and kindly; charitable.",
    "ambiguous": "Open to more than one interpretation; not having one obvious meaning.",
    "resilient": "Able to withstand or recover quickly from difficult conditions.",
    "meticulous": "Showing great attention to detail; very careful and precise.",
    "profound": "Very great or intense; having or showing great knowledge or insight.",
    "candid": "Truthful and straightforward; frank.",
    # Medium
    "pulchritudinous": "Having great physical beauty; comely.",
    "sesquipedalian": "Characterized by long words; long-winded. Literally: a foot and a half long.",
    "defenestration": "The action of throwing someone or something out of a window.",
    "limerence": "The state of being infatuated or obsessed with another person, typically experienced involuntarily.",
    "sonder": "The realization that each random passerby is living a life as vivid and complex as your own.",
    "petrichor": "A pleasant smell that frequently accompanies the first rain after a long period of warm, dry weather.",
    "eigengrau": "The uniform dark gray color seen by the eye in perfect darkness, literally 'intrinsic gray' in German.",
    "alexithymia": "The inability to identify and describe emotions experienced by oneself.",
    "fernweh": "An ache for distant places; a craving for travel. The opposite of homesickness.",
    "hiraeth": "A Welsh word for a deep longing for something, especially one's home or homeland.",
    # Hard
    "borborygmus": "A rumbling or gurgling noise made by the movement of fluid and gas in the intestines.",
    "scurryfunge": "To hastily tidy the house before unexpected visitors arrive.",
    "cachinnation": "Loud or immoderate laughter.",
    "widdershins": "In a direction contrary to the sun's course; counterclockwise.",
    "snollygoster": "A shrewd, unprincipled person, especially a politician.",
    "floccinaucinihilipilification": "The action or habit of estimating something as worthless.",
    "pneumonoultramicroscopicsilicovolcanoconiosis": "An invented long word said to mean a lung disease caused by inhaling very fine silica dust.",
    "supercalifragilisticexpialidocious": "Extraordinarily good; wonderful. Popularized by the 1964 Disney film Mary Poppins.",
    "hippopotomonstrosesquippedaliophobia": "The fear of long words. An ironic coinage.",
    "antidisestablishmentarianism": "Opposition to the disestablishment of the Church of England.",
    # Very obscure
    "agastopia": "Admiration of a particular part of someone's body.",
    "bibble": "To drink often or much; to eat and/or drink noisily.",
    "cabotine": "An actress or actor who plays to the gallery; a show-off.",
    "deasil": "Clockwise or in the direction of the sun's course; the opposite of widdershins.",
    "erinaceous": "Of, pertaining to, or resembling a hedgehog.",
    "firman": "An official decree or order issued by a sovereign in certain historical Islamic states.",
    "gaberlunzie": "A wandering beggar; a licensed mendicant in Scotland.",
    "haruspex": "A religious official in ancient Rome who interpreted omens by inspecting the entrails of sacrificial animals.",
    "iatromechanical": "Relating to a school of medical thought that explained bodily functions in terms of mechanics and physics.",
    "jentacular": "Of or pertaining to breakfast.",
}


def define(word: str) -> str:
    """Look up the definition of a word."""
    key = word.strip().lower()
    if key in WORD_DEFINITIONS:
        return WORD_DEFINITIONS[key]
    return f"Definition not found for: {word}"


def dictionary_schema():
    return {
        "type": "function",
        "function": {
            "name": "define",
            "description": "Look up the definition of a word in the dictionary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "word": {
                        "type": "string",
                        "description": "The word to define"
                    }
                },
                "required": ["word"]
            }
        }
    }


# =============================================================================
# Tool 3: Unit Converter
# =============================================================================

CONVERSION_TABLE = {
    # Length (base: meters)
    ("mile", "km"): 1.60934,
    ("km", "mile"): 1 / 1.60934,
    ("foot", "cm"): 30.48,
    ("foot", "meter"): 0.3048,
    ("feet", "meter"): 0.3048,
    ("feet", "meters"): 0.3048,
    ("inch", "cm"): 2.54,
    ("yard", "meter"): 0.9144,
    ("yard", "meters"): 0.9144,
    ("yards", "meters"): 0.9144,
    ("nautical_mile", "km"): 1.852,
    ("angstrom", "nanometer"): 0.1,
    ("angstrom", "nm"): 0.1,
    ("light_year", "km"): 9.461e12,
    ("astronomical_unit", "light_minute"): 8.317,
    ("au", "light_minute"): 8.317,
    ("planck_length", "meter"): 1.616e-35,
    ("chain", "meter"): 20.1168,
    ("chain", "meters"): 20.1168,
    ("rod", "feet"): 16.5,
    ("rod", "foot"): 16.5,
    ("fathom", "meter"): 1.8288,
    ("fathom", "meters"): 1.8288,
    ("league", "km"): 4.828,
    ("furlong", "meter"): 201.168,
    ("furlong", "meters"): 201.168,
    ("mile", "inch"): 63360,
    ("inch", "mile"): 1 / 63360,
    # Mass
    ("kg", "lb"): 2.20462,
    ("kg", "lbs"): 2.20462,
    ("lb", "kg"): 0.453592,
    ("lbs", "kg"): 0.453592,
    ("oz", "gram"): 28.3495,
    ("oz", "grams"): 28.3495,
    ("oz", "ml"): 29.5735,
    ("lb", "gram"): 453.592,
    ("lbs", "grams"): 453.592,
    ("troy_ounce", "gram"): 31.1035,
    ("troy_ounce", "grams"): 31.1035,
    ("solar_mass", "kg"): 1.989e30,
    # Volume
    ("gallon", "liter"): 3.78541,
    ("gallon", "liters"): 3.78541,
    ("liter", "cup"): 4.22675,
    ("liter", "cups"): 4.22675,
    ("ml", "cup"): 0.00422675,
    ("ml", "cups"): 0.00422675,
    ("barrel", "liter"): 158.987,
    ("barrel", "liters"): 158.987,
    ("gallon", "teaspoon"): 768,
    ("teaspoon", "gallon"): 1 / 768,
    ("barrel", "cup"): 666.667,
    ("cup", "barrel"): 1 / 666.667,
    # Speed
    ("km/h", "mph"): 0.621371,
    ("mph", "km/h"): 1.60934,
    ("knot", "km/h"): 1.852,
    ("knots", "km/h"): 1.852,
    ("furlong_per_fortnight", "m/s"): 201.168 / (14 * 24 * 3600),
    # Pressure
    ("atmosphere", "psi"): 14.696,
    ("atm", "psi"): 14.696,
    ("atmosphere", "mmhg"): 760,
    ("atm", "mmhg"): 760,
    # Energy
    ("btu", "joule"): 1055.06,
    ("btu", "joules"): 1055.06,
    ("calorie", "joule"): 4.184,
    ("calorie", "joules"): 4.184,
    ("ev", "joule"): 1.602e-19,
    ("electron_volt", "joule"): 1.602e-19,
    ("electron_volt", "joules"): 1.602e-19,
    # Power
    ("horsepower", "watt"): 745.7,
    ("horsepower", "watts"): 745.7,
    ("hp", "watt"): 745.7,
    # Area
    ("acre", "sqm"): 4046.86,
    ("acre", "square_meter"): 4046.86,
    ("acre", "square_meters"): 4046.86,
    # Time
    ("year", "second"): 365.25 * 24 * 3600,
    ("year", "seconds"): 365.25 * 24 * 3600,
    ("fortnight", "second"): 14 * 24 * 3600,
    ("fortnight", "seconds"): 14 * 24 * 3600,
    # Astronomical
    ("gigaparsec", "light_year"): 3.2615e9,
    ("gpc", "ly"): 3.2615e9,
    # Physics
    ("gravitational_constant_si", "cgs"): 6.674e-8,
    # Speed of light
    ("c", "m/s"): 299792458,
    ("c", "furlong_per_fortnight"): 1.8026e12,
    # March
    ("march", "minutes"): 31 * 24 * 60,
}


def convert(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between units."""
    fu = from_unit.strip().lower().replace(" ", "_")
    tu = to_unit.strip().lower().replace(" ", "_")

    # Temperature special cases
    if fu in ("celsius", "c", "°c") and tu in ("fahrenheit", "f", "°f"):
        return str(value * 9 / 5 + 32)
    if fu in ("fahrenheit", "f", "°f") and tu in ("celsius", "c", "°c"):
        return str((value - 32) * 5 / 9)

    key = (fu, tu)
    if key in CONVERSION_TABLE:
        return str(value * CONVERSION_TABLE[key])

    rev_key = (tu, fu)
    if rev_key in CONVERSION_TABLE:
        return str(value / CONVERSION_TABLE[rev_key])

    return f"Conversion not found: {from_unit} -> {to_unit}"


def unit_converter_schema():
    return {
        "type": "function",
        "function": {
            "name": "convert",
            "description": "Convert a value from one unit to another. Supports length, mass, volume, temperature, speed, pressure, energy, and more.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "description": "The numerical value to convert"
                    },
                    "from_unit": {
                        "type": "string",
                        "description": "The unit to convert from"
                    },
                    "to_unit": {
                        "type": "string",
                        "description": "The unit to convert to"
                    }
                },
                "required": ["value", "from_unit", "to_unit"]
            }
        }
    }


# =============================================================================
# Tool 4: Date/Time Calculator
# =============================================================================

def date_calc(operation: str, date1: str, date2: str = None) -> str:
    """Perform date/time calculations."""
    try:
        formats = ["%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%m/%d/%Y",
                   "%B %d %Y", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"]

        d1 = None
        if date1:
            for fmt in formats:
                try:
                    d1 = datetime.strptime(date1.strip(), fmt)
                    break
                except ValueError:
                    continue

        d2 = None
        if date2:
            for fmt in formats:
                try:
                    d2 = datetime.strptime(date2.strip(), fmt)
                    break
                except ValueError:
                    continue

        op = operation.strip().lower()

        if op == "day_of_week":
            if d1 is None:
                return f"Cannot parse date: {date1}"
            return d1.strftime("%A")

        elif op == "days_between":
            if d1 is None or d2 is None:
                return "Need two valid dates"
            return str(abs((d2 - d1).days))

        elif op == "add_days":
            if d1 is None:
                return f"Cannot parse date: {date1}"
            days = int(date2) if date2 else 0
            result = d1 + timedelta(days=days)
            return result.strftime("%Y-%m-%d (%A)")

        elif op == "is_leap_year":
            year = int(date1)
            is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
            return f"{year} {'is' if is_leap else 'is not'} a leap year"

        elif op == "date_info":
            if d1 is None:
                return f"Cannot parse date: {date1}"
            day_of_year = d1.timetuple().tm_yday
            iso_week = d1.isocalendar()[1]
            return (f"Date: {d1.strftime('%Y-%m-%d')}, "
                    f"Day: {d1.strftime('%A')}, "
                    f"Day of year: {day_of_year}, "
                    f"ISO week: {iso_week}")

        elif op == "unix_timestamp":
            if d1 is None:
                return f"Cannot parse date: {date1}"
            import calendar
            return str(int(calendar.timegm(d1.timetuple())))

        elif op == "days_in_month":
            import calendar
            if d1:
                return str(calendar.monthrange(d1.year, d1.month)[1])
            parts = date1.split("-")
            return str(calendar.monthrange(int(parts[0]), int(parts[1]))[1])

        else:
            return f"Unknown operation: {operation}"

    except Exception as e:
        return f"Error: {e}"


def date_calc_schema():
    return {
        "type": "function",
        "function": {
            "name": "date_calc",
            "description": "Perform date and time calculations. Supports: day_of_week, days_between, add_days, is_leap_year, date_info, unix_timestamp, days_in_month.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "description": "The operation to perform",
                        "enum": ["day_of_week", "days_between", "add_days", "is_leap_year", "date_info", "unix_timestamp", "days_in_month"]
                    },
                    "date1": {
                        "type": "string",
                        "description": "The first date (various formats: '2025-01-01', 'January 1, 2025')"
                    },
                    "date2": {
                        "type": "string",
                        "description": "Second date or number of days (for add_days)"
                    }
                },
                "required": ["operation", "date1"]
            }
        }
    }


# =============================================================================
# Tool 5: String/Text Manipulation
# =============================================================================

def text_tool(operation: str, text: str, param: str = None) -> str:
    """Perform string/text operations."""
    op = operation.strip().lower()
    try:
        if op == "reverse":
            return text[::-1]
        elif op == "count_chars":
            return str(len(text))
        elif op == "count_words":
            return str(len(text.split()))
        elif op == "replace":
            if param and "|" in param:
                old, new = param.split("|", 1)
                return text.replace(old, new)
            return "Param must be 'old|new'"
        elif op == "uppercase":
            return text.upper()
        elif op == "lowercase":
            return text.lower()
        elif op == "contains":
            return str(param in text) if param else "Need param"
        elif op == "starts_with":
            return str(text.startswith(param)) if param else "Need param"
        elif op == "ends_with":
            return str(text.endswith(param)) if param else "Need param"
        elif op == "count_occurrences":
            return str(text.count(param)) if param else "Need param"
        elif op == "remove_spaces":
            return text.replace(" ", "")
        elif op == "split":
            return str(text.split(param if param else ","))
        elif op == "char_at":
            idx = int(param) if param else 0
            return text[idx] if idx < len(text) else "Index out of range"
        elif op == "substring":
            if param and ":" in param:
                parts = param.split(":")
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if parts[1] else len(text)
                return text[start:end]
            return "Param must be 'start:end'"
        elif op == "unique_chars":
            return str(len(set(text)))
        elif op == "is_palindrome":
            cleaned = re.sub(r'[^a-zA-Z0-9]', '', text).lower()
            return str(cleaned == cleaned[::-1])
        elif op == "count_vowels":
            return str(sum(1 for c in text.lower() if c in "aeiou"))
        elif op == "count_consonants":
            return str(sum(1 for c in text.lower() if c.isalpha() and c not in "aeiou"))
        elif op == "count_uppercase":
            return str(sum(1 for c in text if c.isupper()))
        elif op == "reverse_words":
            return " ".join(text.split()[::-1])
        elif op == "rot13":
            result = []
            for c in text:
                if 'a' <= c <= 'z':
                    result.append(chr((ord(c) - ord('a') + 13) % 26 + ord('a')))
                elif 'A' <= c <= 'Z':
                    result.append(chr((ord(c) - ord('A') + 13) % 26 + ord('A')))
                else:
                    result.append(c)
            return "".join(result)
        elif op == "caesar":
            shift = int(param) if param else 3
            result = []
            for c in text:
                if 'a' <= c <= 'z':
                    result.append(chr((ord(c) - ord('a') + shift) % 26 + ord('a')))
                elif 'A' <= c <= 'Z':
                    result.append(chr((ord(c) - ord('A') + shift) % 26 + ord('A')))
                else:
                    result.append(c)
            return "".join(result)
        elif op == "hamming_distance":
            if not param:
                return "Need second string as param"
            if len(text) != len(param):
                return f"Strings must be same length ({len(text)} vs {len(param)})"
            return str(sum(a != b for a, b in zip(text, param)))
        elif op == "levenshtein":
            if not param:
                return "Need second string as param"
            s1, s2 = text, param
            m, n = len(s1), len(s2)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            for i in range(m + 1):
                dp[i][0] = i
            for j in range(n + 1):
                dp[0][j] = j
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    cost = 0 if s1[i - 1] == s2[j - 1] else 1
                    dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            return str(dp[m][n])
        elif op == "run_length_encode":
            if not text:
                return ""
            result = []
            count = 1
            for i in range(1, len(text)):
                if text[i] == text[i - 1]:
                    count += 1
                else:
                    result.append(f"{text[i - 1]}{count}")
                    count = 1
            result.append(f"{text[-1]}{count}")
            return "".join(result)
        elif op == "base64_decode":
            import base64
            return base64.b64decode(text).decode("utf-8")
        elif op == "ascii_sum_mod256":
            return str(sum(ord(c) for c in text) % 256)
        elif op == "extract_numbers":
            return str(re.findall(r'\d+', text))
        elif op == "interleave":
            if not param:
                return "Need second string as param"
            result = []
            for i in range(max(len(text), len(param))):
                if i < len(text):
                    result.append(text[i])
                if i < len(param):
                    result.append(param[i])
            return "".join(result)
        elif op == "longest_common_substring":
            if not param:
                return "Need second string as param"
            s1, s2 = text, param
            m, n = len(s1), len(s2)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            max_len = 0
            end_idx = 0
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    if s1[i - 1] == s2[j - 1]:
                        dp[i][j] = dp[i - 1][j - 1] + 1
                        if dp[i][j] > max_len:
                            max_len = dp[i][j]
                            end_idx = i
            return s1[end_idx - max_len:end_idx] if max_len > 0 else ""
        elif op == "jaccard_char_similarity":
            if not param:
                return "Need second string as param"
            set1, set2 = set(text), set(param)
            inter = len(set1 & set2)
            union = len(set1 | set2)
            return str(inter / union if union > 0 else 0.0)
        else:
            return f"Unknown operation: {operation}"
    except Exception as e:
        return f"Error: {e}"


def text_tool_schema():
    return {
        "type": "function",
        "function": {
            "name": "text_tool",
            "description": "Perform text and string manipulation operations including reverse, count, replace, encode/decode, distance metrics, and more.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "description": "The text operation to perform"
                    },
                    "text": {
                        "type": "string",
                        "description": "The input text to operate on"
                    },
                    "param": {
                        "type": "string",
                        "description": "Optional parameter (replacement text, second string, etc.)"
                    }
                },
                "required": ["operation", "text"]
            }
        }
    }


# =============================================================================
# Schema registry
# =============================================================================

TOOL_SCHEMAS = {
    "calculator": calculator_schema(),
    "dictionary": dictionary_schema(),
    "unit_converter": unit_converter_schema(),
    "date_calc": date_calc_schema(),
    "text_tool": text_tool_schema(),
}

TOOL_FUNCTIONS = {
    "calculator": calculator,
    "define": define,
    "convert": convert,
    "date_calc": date_calc,
    "text_tool": text_tool,
}
