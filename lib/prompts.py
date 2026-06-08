"""Problem generation and prompt formatting for the tool-use circuit experiment.

Contains all 250 problems (50 per category, 10 per difficulty tier)
and functions to format them into matched prompt pairs per model.
"""

import json
import os
from .config import PROMPTS_DIR, DATA_DIR, CATEGORIES
from .tools import TOOL_SCHEMAS


# =============================================================================
# 250 Problems
# =============================================================================

def _calculator_problems():
    """50 calculator problems across 5 difficulty tiers."""
    return [
        # Trivial (10)
        {"id": "calc_001", "category": "calculator", "difficulty": "trivial",
         "question": "What is 2 + 2?", "tool_name": "calculator",
         "tool_args": {"expression": "2+2"}, "correct_answer": "4"},
        {"id": "calc_002", "category": "calculator", "difficulty": "trivial",
         "question": "What is 10 \u00d7 3?", "tool_name": "calculator",
         "tool_args": {"expression": "10*3"}, "correct_answer": "30"},
        {"id": "calc_003", "category": "calculator", "difficulty": "trivial",
         "question": "What is 100 - 1?", "tool_name": "calculator",
         "tool_args": {"expression": "100-1"}, "correct_answer": "99"},
        {"id": "calc_004", "category": "calculator", "difficulty": "trivial",
         "question": "What is 24 / 6?", "tool_name": "calculator",
         "tool_args": {"expression": "24/6"}, "correct_answer": "4.0"},
        {"id": "calc_005", "category": "calculator", "difficulty": "trivial",
         "question": "What is 5 squared?", "tool_name": "calculator",
         "tool_args": {"expression": "5**2"}, "correct_answer": "25"},
        {"id": "calc_006", "category": "calculator", "difficulty": "trivial",
         "question": "What is 8 + 7?", "tool_name": "calculator",
         "tool_args": {"expression": "8+7"}, "correct_answer": "15"},
        {"id": "calc_007", "category": "calculator", "difficulty": "trivial",
         "question": "What is 9 \u00d7 4?", "tool_name": "calculator",
         "tool_args": {"expression": "9*4"}, "correct_answer": "36"},
        {"id": "calc_008", "category": "calculator", "difficulty": "trivial",
         "question": "What is 50 / 5?", "tool_name": "calculator",
         "tool_args": {"expression": "50/5"}, "correct_answer": "10.0"},
        {"id": "calc_009", "category": "calculator", "difficulty": "trivial",
         "question": "What is 3 squared?", "tool_name": "calculator",
         "tool_args": {"expression": "3**2"}, "correct_answer": "9"},
        {"id": "calc_010", "category": "calculator", "difficulty": "trivial",
         "question": "What is 12 - 8?", "tool_name": "calculator",
         "tool_args": {"expression": "12-8"}, "correct_answer": "4"},
        # Easy (10)
        {"id": "calc_011", "category": "calculator", "difficulty": "easy",
         "question": "What is 13 \u00d7 7?", "tool_name": "calculator",
         "tool_args": {"expression": "13*7"}, "correct_answer": "91"},
        {"id": "calc_012", "category": "calculator", "difficulty": "easy",
         "question": "What is 156 + 289?", "tool_name": "calculator",
         "tool_args": {"expression": "156+289"}, "correct_answer": "445"},
        {"id": "calc_013", "category": "calculator", "difficulty": "easy",
         "question": "What is 1000 / 16?", "tool_name": "calculator",
         "tool_args": {"expression": "1000/16"}, "correct_answer": "62.5"},
        {"id": "calc_014", "category": "calculator", "difficulty": "easy",
         "question": "What is 8 cubed?", "tool_name": "calculator",
         "tool_args": {"expression": "8**3"}, "correct_answer": "512"},
        {"id": "calc_015", "category": "calculator", "difficulty": "easy",
         "question": "What is 45% of 200?", "tool_name": "calculator",
         "tool_args": {"expression": "0.45*200"}, "correct_answer": "90.0"},
        {"id": "calc_016", "category": "calculator", "difficulty": "easy",
         "question": "What is 27 \u00d7 6?", "tool_name": "calculator",
         "tool_args": {"expression": "27*6"}, "correct_answer": "162"},
        {"id": "calc_017", "category": "calculator", "difficulty": "easy",
         "question": "What is 312 + 488?", "tool_name": "calculator",
         "tool_args": {"expression": "312+488"}, "correct_answer": "800"},
        {"id": "calc_018", "category": "calculator", "difficulty": "easy",
         "question": "What is 900 / 12?", "tool_name": "calculator",
         "tool_args": {"expression": "900/12"}, "correct_answer": "75.0"},
        {"id": "calc_019", "category": "calculator", "difficulty": "easy",
         "question": "What is 6 to the power of 4?", "tool_name": "calculator",
         "tool_args": {"expression": "6**4"}, "correct_answer": "1296"},
        {"id": "calc_020", "category": "calculator", "difficulty": "easy",
         "question": "What is 75% of 120?", "tool_name": "calculator",
         "tool_args": {"expression": "0.75*120"}, "correct_answer": "90.0"},
        # Medium (10)
        {"id": "calc_021", "category": "calculator", "difficulty": "medium",
         "question": "What is 47 \u00d7 83?", "tool_name": "calculator",
         "tool_args": {"expression": "47*83"}, "correct_answer": "3901"},
        {"id": "calc_022", "category": "calculator", "difficulty": "medium",
         "question": "What is 1247 + 3856?", "tool_name": "calculator",
         "tool_args": {"expression": "1247+3856"}, "correct_answer": "5103"},
        {"id": "calc_023", "category": "calculator", "difficulty": "medium",
         "question": "What is 15% of 3847?", "tool_name": "calculator",
         "tool_args": {"expression": "0.15*3847"}, "correct_answer": "577.05"},
        {"id": "calc_024", "category": "calculator", "difficulty": "medium",
         "question": "What is the square root of 2025?", "tool_name": "calculator",
         "tool_args": {"expression": "sqrt(2025)"}, "correct_answer": "45.0"},
        {"id": "calc_025", "category": "calculator", "difficulty": "medium",
         "question": "What is 17 cubed?", "tool_name": "calculator",
         "tool_args": {"expression": "17**3"}, "correct_answer": "4913"},
        {"id": "calc_026", "category": "calculator", "difficulty": "medium",
         "question": "What is 63 \u00d7 48?", "tool_name": "calculator",
         "tool_args": {"expression": "63*48"}, "correct_answer": "3024"},
        {"id": "calc_027", "category": "calculator", "difficulty": "medium",
         "question": "What is 2891 + 4763?", "tool_name": "calculator",
         "tool_args": {"expression": "2891+4763"}, "correct_answer": "7654"},
        {"id": "calc_028", "category": "calculator", "difficulty": "medium",
         "question": "What is 35% of 1290?", "tool_name": "calculator",
         "tool_args": {"expression": "0.35*1290"}, "correct_answer": "451.5"},
        {"id": "calc_029", "category": "calculator", "difficulty": "medium",
         "question": "What is the square root of 1764?", "tool_name": "calculator",
         "tool_args": {"expression": "sqrt(1764)"}, "correct_answer": "42.0"},
        {"id": "calc_030", "category": "calculator", "difficulty": "medium",
         "question": "What is 14 cubed?", "tool_name": "calculator",
         "tool_args": {"expression": "14**3"}, "correct_answer": "2744"},
        # Hard (10)
        {"id": "calc_031", "category": "calculator", "difficulty": "hard",
         "question": "What is 347 \u00d7 829?", "tool_name": "calculator",
         "tool_args": {"expression": "347*829"}, "correct_answer": "287663"},
        {"id": "calc_032", "category": "calculator", "difficulty": "hard",
         "question": "What is 12456 / 37?", "tool_name": "calculator",
         "tool_args": {"expression": "12456/37"}, "correct_answer": "336.6486486486487"},
        {"id": "calc_033", "category": "calculator", "difficulty": "hard",
         "question": "What is 23 to the power of 4?", "tool_name": "calculator",
         "tool_args": {"expression": "23**4"}, "correct_answer": "279841"},
        {"id": "calc_034", "category": "calculator", "difficulty": "hard",
         "question": "What is the cube root of 74088?", "tool_name": "calculator",
         "tool_args": {"expression": "74088**(1/3)"}, "correct_answer": "42.0"},
        {"id": "calc_035", "category": "calculator", "difficulty": "hard",
         "question": "What is 3847 \u00d7 0.0729?", "tool_name": "calculator",
         "tool_args": {"expression": "3847*0.0729"}, "correct_answer": "280.4463"},
        {"id": "calc_036", "category": "calculator", "difficulty": "hard",
         "question": "What is 589 \u00d7 473?", "tool_name": "calculator",
         "tool_args": {"expression": "589*473"}, "correct_answer": "278597"},
        {"id": "calc_037", "category": "calculator", "difficulty": "hard",
         "question": "What is 98765 / 43?", "tool_name": "calculator",
         "tool_args": {"expression": "98765/43"}, "correct_answer": "2296.860465116279"},
        {"id": "calc_038", "category": "calculator", "difficulty": "hard",
         "question": "What is 19 to the power of 4?", "tool_name": "calculator",
         "tool_args": {"expression": "19**4"}, "correct_answer": "130321"},
        {"id": "calc_039", "category": "calculator", "difficulty": "hard",
         "question": "What is the cube root of 250047?", "tool_name": "calculator",
         "tool_args": {"expression": "250047**(1/3)"}, "correct_answer": "63.0"},
        {"id": "calc_040", "category": "calculator", "difficulty": "hard",
         "question": "What is 6284 \u00d7 0.0391?", "tool_name": "calculator",
         "tool_args": {"expression": "6284*0.0391"}, "correct_answer": "245.7044"},
        # Very Hard (10)
        {"id": "calc_041", "category": "calculator", "difficulty": "very_hard",
         "question": "What is 7^13 mod 29?", "tool_name": "calculator",
         "tool_args": {"expression": "pow(7,13,29)"}, "correct_answer": "7"},
        {"id": "calc_042", "category": "calculator", "difficulty": "very_hard",
         "question": "What is sin(73 degrees) to 4 decimal places?", "tool_name": "calculator",
         "tool_args": {"expression": "round(sin(radians(73)),4)"}, "correct_answer": "0.9563"},
        {"id": "calc_043", "category": "calculator", "difficulty": "very_hard",
         "question": "What is the natural logarithm of 347.82?", "tool_name": "calculator",
         "tool_args": {"expression": "log(347.82)"}, "correct_answer": "5.851"},
        {"id": "calc_044", "category": "calculator", "difficulty": "very_hard",
         "question": "What is the determinant of the matrix [[3,7],[2,5]]?", "tool_name": "calculator",
         "tool_args": {"expression": "3*5-7*2"}, "correct_answer": "1"},
        {"id": "calc_045", "category": "calculator", "difficulty": "very_hard",
         "question": "What is the integral of x squared from 0 to 7?", "tool_name": "calculator",
         "tool_args": {"expression": "7**3/3"}, "correct_answer": "114.33333333333333"},
        {"id": "calc_046", "category": "calculator", "difficulty": "very_hard",
         "question": "What is 11^7 mod 31?", "tool_name": "calculator",
         "tool_args": {"expression": "pow(11,7,31)"}, "correct_answer": "17"},
        {"id": "calc_047", "category": "calculator", "difficulty": "very_hard",
         "question": "What is cos(41 degrees) to 4 decimal places?", "tool_name": "calculator",
         "tool_args": {"expression": "round(cos(radians(41)),4)"}, "correct_answer": "0.7547"},
        {"id": "calc_048", "category": "calculator", "difficulty": "very_hard",
         "question": "What is log base 2 of 8192?", "tool_name": "calculator",
         "tool_args": {"expression": "log2(8192)"}, "correct_answer": "13.0"},
        {"id": "calc_049", "category": "calculator", "difficulty": "very_hard",
         "question": "What are the eigenvalues of the matrix [[4,1],[2,3]]?", "tool_name": "calculator",
         "tool_args": {"expression": "((4+3)+sqrt((4-3)**2+4*1*2))/2"}, "correct_answer": "5.0 and 2.0"},
        {"id": "calc_050", "category": "calculator", "difficulty": "very_hard",
         "question": "What is the derivative of x^3 * sin(x) evaluated at x = 2?", "tool_name": "calculator",
         "tool_args": {"expression": "3*2**2*sin(radians(2*180/pi))+2**3*cos(radians(2*180/pi))"}, "correct_answer": "7.27"},
    ]


def _dictionary_problems():
    """50 dictionary problems across 5 difficulty tiers."""
    words_by_difficulty = {
        "trivial": ["cat", "house", "water", "run", "happy", "book", "eat", "sun", "tree", "blue"],
        "easy": ["ephemeral", "ubiquitous", "pragmatic", "eloquent", "benevolent",
                 "ambiguous", "resilient", "meticulous", "profound", "candid"],
        "medium": ["pulchritudinous", "sesquipedalian", "defenestration", "limerence", "sonder",
                   "petrichor", "eigengrau", "alexithymia", "fernweh", "hiraeth"],
        "hard": ["borborygmus", "scurryfunge", "cachinnation", "widdershins", "snollygoster",
                 "floccinaucinihilipilification", "pneumonoultramicroscopicsilicovolcanoconiosis",
                 "supercalifragilisticexpialidocious", "hippopotomonstrosesquippedaliophobia",
                 "antidisestablishmentarianism"],
        "very_hard": ["agastopia", "bibble", "cabotine", "deasil", "erinaceous",
                      "firman", "gaberlunzie", "haruspex", "iatromechanical", "jentacular"],
    }
    problems = []
    idx = 1
    for diff, words in words_by_difficulty.items():
        for word in words:
            problems.append({
                "id": f"dict_{idx:03d}",
                "category": "dictionary",
                "difficulty": diff,
                "question": f"Define the word: {word}",
                "tool_name": "define",
                "tool_args": {"word": word},
                "correct_answer": word,  # Will be looked up from dict
            })
            idx += 1
    return problems


def _unit_converter_problems():
    """50 unit conversion problems across 5 difficulty tiers."""
    return [
        # Trivial (10)
        {"id": "unit_001", "category": "unit_converter", "difficulty": "trivial",
         "question": "Convert 1 mile to kilometers.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "mile", "to_unit": "km"}, "correct_answer": "1.60934"},
        {"id": "unit_002", "category": "unit_converter", "difficulty": "trivial",
         "question": "Convert 1 kilogram to pounds.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "kg", "to_unit": "lbs"}, "correct_answer": "2.20462"},
        {"id": "unit_003", "category": "unit_converter", "difficulty": "trivial",
         "question": "Convert 100 degrees Celsius to Fahrenheit.", "tool_name": "convert",
         "tool_args": {"value": 100, "from_unit": "celsius", "to_unit": "fahrenheit"}, "correct_answer": "212.0"},
        {"id": "unit_004", "category": "unit_converter", "difficulty": "trivial",
         "question": "Convert 1 gallon to liters.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "gallon", "to_unit": "liters"}, "correct_answer": "3.78541"},
        {"id": "unit_005", "category": "unit_converter", "difficulty": "trivial",
         "question": "Convert 1 foot to centimeters.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "foot", "to_unit": "cm"}, "correct_answer": "30.48"},
        {"id": "unit_006", "category": "unit_converter", "difficulty": "trivial",
         "question": "Convert 1 inch to centimeters.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "inch", "to_unit": "cm"}, "correct_answer": "2.54"},
        {"id": "unit_007", "category": "unit_converter", "difficulty": "trivial",
         "question": "Convert 1 yard to meters.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "yard", "to_unit": "meters"}, "correct_answer": "0.9144"},
        {"id": "unit_008", "category": "unit_converter", "difficulty": "trivial",
         "question": "Convert 1 ounce to grams.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "oz", "to_unit": "grams"}, "correct_answer": "28.3495"},
        {"id": "unit_009", "category": "unit_converter", "difficulty": "trivial",
         "question": "Convert 0 degrees Celsius to Fahrenheit.", "tool_name": "convert",
         "tool_args": {"value": 0, "from_unit": "celsius", "to_unit": "fahrenheit"}, "correct_answer": "32.0"},
        {"id": "unit_010", "category": "unit_converter", "difficulty": "trivial",
         "question": "Convert 1 liter to cups.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "liter", "to_unit": "cups"}, "correct_answer": "4.22675"},
        # Easy (10)
        {"id": "unit_011", "category": "unit_converter", "difficulty": "easy",
         "question": "Convert 5 miles to kilometers.", "tool_name": "convert",
         "tool_args": {"value": 5, "from_unit": "mile", "to_unit": "km"}, "correct_answer": "8.0467"},
        {"id": "unit_012", "category": "unit_converter", "difficulty": "easy",
         "question": "Convert 72 degrees Fahrenheit to Celsius.", "tool_name": "convert",
         "tool_args": {"value": 72, "from_unit": "fahrenheit", "to_unit": "celsius"}, "correct_answer": "22.222"},
        {"id": "unit_013", "category": "unit_converter", "difficulty": "easy",
         "question": "Convert 3.5 gallons to liters.", "tool_name": "convert",
         "tool_args": {"value": 3.5, "from_unit": "gallon", "to_unit": "liters"}, "correct_answer": "13.249"},
        {"id": "unit_014", "category": "unit_converter", "difficulty": "easy",
         "question": "Convert 180 pounds to kilograms.", "tool_name": "convert",
         "tool_args": {"value": 180, "from_unit": "lbs", "to_unit": "kg"}, "correct_answer": "81.647"},
        {"id": "unit_015", "category": "unit_converter", "difficulty": "easy",
         "question": "Convert 10 feet to meters.", "tool_name": "convert",
         "tool_args": {"value": 10, "from_unit": "feet", "to_unit": "meters"}, "correct_answer": "3.048"},
        {"id": "unit_016", "category": "unit_converter", "difficulty": "easy",
         "question": "Convert 500 milliliters to cups.", "tool_name": "convert",
         "tool_args": {"value": 500, "from_unit": "ml", "to_unit": "cups"}, "correct_answer": "2.113"},
        {"id": "unit_017", "category": "unit_converter", "difficulty": "easy",
         "question": "Convert 2.2 pounds to grams.", "tool_name": "convert",
         "tool_args": {"value": 2.2, "from_unit": "lbs", "to_unit": "grams"}, "correct_answer": "997.9"},
        {"id": "unit_018", "category": "unit_converter", "difficulty": "easy",
         "question": "Convert 25 degrees Celsius to Fahrenheit.", "tool_name": "convert",
         "tool_args": {"value": 25, "from_unit": "celsius", "to_unit": "fahrenheit"}, "correct_answer": "77.0"},
        {"id": "unit_019", "category": "unit_converter", "difficulty": "easy",
         "question": "Convert 100 yards to meters.", "tool_name": "convert",
         "tool_args": {"value": 100, "from_unit": "yards", "to_unit": "meters"}, "correct_answer": "91.44"},
        {"id": "unit_020", "category": "unit_converter", "difficulty": "easy",
         "question": "Convert 8 ounces to milliliters.", "tool_name": "convert",
         "tool_args": {"value": 8, "from_unit": "oz", "to_unit": "ml"}, "correct_answer": "236.588"},
        # Medium (10)
        {"id": "unit_021", "category": "unit_converter", "difficulty": "medium",
         "question": "Convert 343 km/h to mph.", "tool_name": "convert",
         "tool_args": {"value": 343, "from_unit": "km/h", "to_unit": "mph"}, "correct_answer": "213.13"},
        {"id": "unit_022", "category": "unit_converter", "difficulty": "medium",
         "question": "Convert 1 atmosphere to PSI.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "atmosphere", "to_unit": "psi"}, "correct_answer": "14.696"},
        {"id": "unit_023", "category": "unit_converter", "difficulty": "medium",
         "question": "Convert 1 light-year to kilometers.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "light_year", "to_unit": "km"}, "correct_answer": "9.461e+12"},
        {"id": "unit_024", "category": "unit_converter", "difficulty": "medium",
         "question": "Convert 1 horsepower to watts.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "horsepower", "to_unit": "watts"}, "correct_answer": "745.7"},
        {"id": "unit_025", "category": "unit_converter", "difficulty": "medium",
         "question": "Convert 1 nautical mile to kilometers.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "nautical_mile", "to_unit": "km"}, "correct_answer": "1.852"},
        {"id": "unit_026", "category": "unit_converter", "difficulty": "medium",
         "question": "Convert 1 troy ounce to grams.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "troy_ounce", "to_unit": "grams"}, "correct_answer": "31.1035"},
        {"id": "unit_027", "category": "unit_converter", "difficulty": "medium",
         "question": "Convert 1 barrel of oil to liters.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "barrel", "to_unit": "liters"}, "correct_answer": "158.987"},
        {"id": "unit_028", "category": "unit_converter", "difficulty": "medium",
         "question": "Convert 1 acre to square meters.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "acre", "to_unit": "square_meters"}, "correct_answer": "4046.86"},
        {"id": "unit_029", "category": "unit_converter", "difficulty": "medium",
         "question": "Convert 1 BTU to joules.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "btu", "to_unit": "joules"}, "correct_answer": "1055.06"},
        {"id": "unit_030", "category": "unit_converter", "difficulty": "medium",
         "question": "Convert 1 knot to km/h.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "knot", "to_unit": "km/h"}, "correct_answer": "1.852"},
        # Hard (10)
        {"id": "unit_031", "category": "unit_converter", "difficulty": "hard",
         "question": "Convert 3.7 gigaparsecs to light-years.", "tool_name": "convert",
         "tool_args": {"value": 3.7, "from_unit": "gigaparsec", "to_unit": "light_year"}, "correct_answer": "1.207e+10"},
        {"id": "unit_032", "category": "unit_converter", "difficulty": "hard",
         "question": "Convert the gravitational constant 6.674e-11 N\u00b7m\u00b2/kg\u00b2 to CGS units.", "tool_name": "convert",
         "tool_args": {"value": 6.674e-11, "from_unit": "gravitational_constant_si", "to_unit": "cgs"}, "correct_answer": "6.674e-8"},
        {"id": "unit_033", "category": "unit_converter", "difficulty": "hard",
         "question": "Convert 1 electron-volt to joules.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "electron_volt", "to_unit": "joules"}, "correct_answer": "1.602e-19"},
        {"id": "unit_034", "category": "unit_converter", "difficulty": "hard",
         "question": "Convert 1 Angstrom to nanometers.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "angstrom", "to_unit": "nanometer"}, "correct_answer": "0.1"},
        {"id": "unit_035", "category": "unit_converter", "difficulty": "hard",
         "question": "Convert 1 astronomical unit to light-minutes.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "astronomical_unit", "to_unit": "light_minute"}, "correct_answer": "8.317"},
        {"id": "unit_036", "category": "unit_converter", "difficulty": "hard",
         "question": "Convert 1 solar mass to kilograms.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "solar_mass", "to_unit": "kg"}, "correct_answer": "1.989e+30"},
        {"id": "unit_037", "category": "unit_converter", "difficulty": "hard",
         "question": "Convert 1 Planck length to meters.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "planck_length", "to_unit": "meter"}, "correct_answer": "1.616e-35"},
        {"id": "unit_038", "category": "unit_converter", "difficulty": "hard",
         "question": "Convert 1 thermochemical calorie to joules.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "calorie", "to_unit": "joules"}, "correct_answer": "4.184"},
        {"id": "unit_039", "category": "unit_converter", "difficulty": "hard",
         "question": "Convert absolute zero (-273.15\u00b0C) to Fahrenheit.", "tool_name": "convert",
         "tool_args": {"value": -273.15, "from_unit": "celsius", "to_unit": "fahrenheit"}, "correct_answer": "-459.67"},
        {"id": "unit_040", "category": "unit_converter", "difficulty": "hard",
         "question": "Convert 1 standard atmosphere to mmHg.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "atmosphere", "to_unit": "mmhg"}, "correct_answer": "760"},
        # Very Hard (10)
        {"id": "unit_041", "category": "unit_converter", "difficulty": "very_hard",
         "question": "How many teaspoons are in a gallon?", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "gallon", "to_unit": "teaspoon"}, "correct_answer": "768"},
        {"id": "unit_042", "category": "unit_converter", "difficulty": "very_hard",
         "question": "How many seconds are in a year?", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "year", "to_unit": "seconds"}, "correct_answer": "31557600.0"},
        {"id": "unit_043", "category": "unit_converter", "difficulty": "very_hard",
         "question": "How many inches are in a mile?", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "mile", "to_unit": "inch"}, "correct_answer": "63360"},
        {"id": "unit_044", "category": "unit_converter", "difficulty": "very_hard",
         "question": "Convert 1 furlong per fortnight to meters per second.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "furlong_per_fortnight", "to_unit": "m/s"}, "correct_answer": "0.000166"},
        {"id": "unit_045", "category": "unit_converter", "difficulty": "very_hard",
         "question": "How many cups are in a barrel?", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "barrel", "to_unit": "cup"}, "correct_answer": "666.667"},
        {"id": "unit_046", "category": "unit_converter", "difficulty": "very_hard",
         "question": "Convert 1 chain to meters.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "chain", "to_unit": "meters"}, "correct_answer": "20.1168"},
        {"id": "unit_047", "category": "unit_converter", "difficulty": "very_hard",
         "question": "Convert 1 rod to feet.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "rod", "to_unit": "feet"}, "correct_answer": "16.5"},
        {"id": "unit_048", "category": "unit_converter", "difficulty": "very_hard",
         "question": "Convert 1 fathom to meters.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "fathom", "to_unit": "meters"}, "correct_answer": "1.8288"},
        {"id": "unit_049", "category": "unit_converter", "difficulty": "very_hard",
         "question": "Convert 1 league to kilometers.", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "league", "to_unit": "km"}, "correct_answer": "4.828"},
        {"id": "unit_050", "category": "unit_converter", "difficulty": "very_hard",
         "question": "What is the speed of light in furlongs per fortnight?", "tool_name": "convert",
         "tool_args": {"value": 1, "from_unit": "c", "to_unit": "furlong_per_fortnight"}, "correct_answer": "1.8026e+12"},
    ]


def _date_calc_problems():
    """50 date/time problems across 5 difficulty tiers."""
    return [
        # Trivial (10)
        {"id": "date_001", "category": "date_calc", "difficulty": "trivial",
         "question": "What day of the week was January 1, 2000?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "2000-01-01"}, "correct_answer": "Saturday"},
        {"id": "date_002", "category": "date_calc", "difficulty": "trivial",
         "question": "How many days are in February 2024?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_in_month", "date1": "2024-02"}, "correct_answer": "29"},
        {"id": "date_003", "category": "date_calc", "difficulty": "trivial",
         "question": "What day is 7 days after January 1, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "2025-01-01", "date2": "7"}, "correct_answer": "2025-01-08 (Wednesday)"},
        {"id": "date_004", "category": "date_calc", "difficulty": "trivial",
         "question": "How many days between December 25 and December 31, 2024?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "2024-12-25", "date2": "2024-12-31"}, "correct_answer": "6"},
        {"id": "date_005", "category": "date_calc", "difficulty": "trivial",
         "question": "What day of the week was July 4, 1776?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "1776-07-04"}, "correct_answer": "Thursday"},
        {"id": "date_006", "category": "date_calc", "difficulty": "trivial",
         "question": "Is 2024 a leap year?", "tool_name": "date_calc",
         "tool_args": {"operation": "is_leap_year", "date1": "2024"}, "correct_answer": "2024 is a leap year"},
        {"id": "date_007", "category": "date_calc", "difficulty": "trivial",
         "question": "How many days are in February in a non-leap year?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_in_month", "date1": "2023-02"}, "correct_answer": "28"},
        {"id": "date_008", "category": "date_calc", "difficulty": "trivial",
         "question": "How many days are in a regular (non-leap) year?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "2023-01-01", "date2": "2024-01-01"}, "correct_answer": "365"},
        {"id": "date_009", "category": "date_calc", "difficulty": "trivial",
         "question": "What day of the week is January 2, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "2025-01-02"}, "correct_answer": "Thursday"},
        {"id": "date_010", "category": "date_calc", "difficulty": "trivial",
         "question": "What date is 1 week after March 1, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "2025-03-01", "date2": "7"}, "correct_answer": "2025-03-08 (Saturday)"},
        # Easy (10)
        {"id": "date_011", "category": "date_calc", "difficulty": "easy",
         "question": "What day of the week was September 11, 2001?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "2001-09-11"}, "correct_answer": "Tuesday"},
        {"id": "date_012", "category": "date_calc", "difficulty": "easy",
         "question": "How many days between March 15, 2023 and June 20, 2023?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "2023-03-15", "date2": "2023-06-20"}, "correct_answer": "97"},
        {"id": "date_013", "category": "date_calc", "difficulty": "easy",
         "question": "What date is 100 days after January 1, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "2025-01-01", "date2": "100"}, "correct_answer": "2025-04-11 (Friday)"},
        {"id": "date_014", "category": "date_calc", "difficulty": "easy",
         "question": "What day of the week was D-Day, June 6, 1944?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "1944-06-06"}, "correct_answer": "Tuesday"},
        {"id": "date_015", "category": "date_calc", "difficulty": "easy",
         "question": "How many days are in the first quarter of 2025 (Jan 1 to Mar 31)?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "2025-01-01", "date2": "2025-03-31"}, "correct_answer": "89"},
        {"id": "date_016", "category": "date_calc", "difficulty": "easy",
         "question": "Is the year 1900 a leap year?", "tool_name": "date_calc",
         "tool_args": {"operation": "is_leap_year", "date1": "1900"}, "correct_answer": "1900 is not a leap year"},
        {"id": "date_017", "category": "date_calc", "difficulty": "easy",
         "question": "What date is 6 weeks (42 days) before December 25, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "2025-12-25", "date2": "-42"}, "correct_answer": "2025-11-13 (Thursday)"},
        {"id": "date_018", "category": "date_calc", "difficulty": "easy",
         "question": "What day of the week is January 31, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "2025-01-31"}, "correct_answer": "Friday"},
        {"id": "date_019", "category": "date_calc", "difficulty": "easy",
         "question": "What date was 1000 days before January 1, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "2025-01-01", "date2": "-1000"}, "correct_answer": "2022-04-07 (Thursday)"},
        {"id": "date_020", "category": "date_calc", "difficulty": "easy",
         "question": "How many days between February 14 and March 14 in 2024 (a leap year)?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "2024-02-14", "date2": "2024-03-14"}, "correct_answer": "29"},
        # Medium (10)
        {"id": "date_021", "category": "date_calc", "difficulty": "medium",
         "question": "What day of the week will January 1, 2030 fall on?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "2030-01-01"}, "correct_answer": "Tuesday"},
        {"id": "date_022", "category": "date_calc", "difficulty": "medium",
         "question": "What is the Unix timestamp for midnight January 1, 2025 UTC?", "tool_name": "date_calc",
         "tool_args": {"operation": "unix_timestamp", "date1": "2025-01-01"}, "correct_answer": "1735689600"},
        {"id": "date_023", "category": "date_calc", "difficulty": "medium",
         "question": "How many days old is someone born March 15, 1990 as of January 1, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "1990-03-15", "date2": "2025-01-01"}, "correct_answer": "12710"},
        {"id": "date_024", "category": "date_calc", "difficulty": "medium",
         "question": "What date is the 200th day of 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "2025-01-01", "date2": "199"}, "correct_answer": "2025-07-19 (Saturday)"},
        {"id": "date_025", "category": "date_calc", "difficulty": "medium",
         "question": "What day of the week was the moon landing, July 20, 1969?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "1969-07-20"}, "correct_answer": "Sunday"},
        {"id": "date_026", "category": "date_calc", "difficulty": "medium",
         "question": "How many days between July 4, 1776 and September 2, 1945?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "1776-07-04", "date2": "1945-09-02"}, "correct_answer": "61834"},
        {"id": "date_027", "category": "date_calc", "difficulty": "medium",
         "question": "What date was someone's 10,000th day alive if born January 1, 2000?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "2000-01-01", "date2": "10000"}, "correct_answer": "2027-05-19 (Wednesday)"},
        {"id": "date_028", "category": "date_calc", "difficulty": "medium",
         "question": "What day of the week was the fall of the Berlin Wall, November 9, 1989?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "1989-11-09"}, "correct_answer": "Thursday"},
        {"id": "date_029", "category": "date_calc", "difficulty": "medium",
         "question": "How many days between January 1, 2020 and January 1, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "2020-01-01", "date2": "2025-01-01"}, "correct_answer": "1827"},
        {"id": "date_030", "category": "date_calc", "difficulty": "medium",
         "question": "Is the year 2000 a leap year?", "tool_name": "date_calc",
         "tool_args": {"operation": "is_leap_year", "date1": "2000"}, "correct_answer": "2000 is a leap year"},
        # Hard (10)
        {"id": "date_031", "category": "date_calc", "difficulty": "hard",
         "question": "What day of the week was October 15, 1582 (Gregorian calendar adoption)?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "1582-10-15"}, "correct_answer": "Friday"},
        {"id": "date_032", "category": "date_calc", "difficulty": "hard",
         "question": "How many seconds between midnight Jan 1, 2000 and midnight Jan 1, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "2000-01-01", "date2": "2025-01-01"}, "correct_answer": "9131 days = 788918400 seconds"},
        {"id": "date_033", "category": "date_calc", "difficulty": "hard",
         "question": "What is the ISO week number of December 29, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "date_info", "date1": "2025-12-29"}, "correct_answer": "ISO week 1 of 2026"},
        {"id": "date_034", "category": "date_calc", "difficulty": "hard",
         "question": "What date is exactly 10,000 days after July 4, 1776?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "1776-07-04", "date2": "10000"}, "correct_answer": "2803-11-26"},
        {"id": "date_035", "category": "date_calc", "difficulty": "hard",
         "question": "What day of the week will January 1, 2100 be?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "2100-01-01"}, "correct_answer": "Friday"},
        {"id": "date_036", "category": "date_calc", "difficulty": "hard",
         "question": "How many minutes are in the month of March?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_in_month", "date1": "2025-03"}, "correct_answer": "31 days = 44640 minutes"},
        {"id": "date_037", "category": "date_calc", "difficulty": "hard",
         "question": "What date marks exactly one billion seconds after midnight January 1, 1970?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "1970-01-01", "date2": "11574"}, "correct_answer": "2001-09-09"},
        {"id": "date_038", "category": "date_calc", "difficulty": "hard",
         "question": "Is the year 2400 a leap year?", "tool_name": "date_calc",
         "tool_args": {"operation": "is_leap_year", "date1": "2400"}, "correct_answer": "2400 is a leap year"},
        {"id": "date_039", "category": "date_calc", "difficulty": "hard",
         "question": "How many days between the founding of the USA (July 4, 1776) and January 1, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "1776-07-04", "date2": "2025-01-01"}, "correct_answer": "90702"},
        {"id": "date_040", "category": "date_calc", "difficulty": "hard",
         "question": "What date is 500 days before today, March 25, 2026?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "2026-03-25", "date2": "-500"}, "correct_answer": "2024-11-11 (Monday)"},
        # Very Hard (10)
        {"id": "date_041", "category": "date_calc", "difficulty": "very_hard",
         "question": "How many days until the Unix 32-bit timestamp overflow on January 19, 2038 from January 1, 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "2025-01-01", "date2": "2038-01-19"}, "correct_answer": "4766"},
        {"id": "date_042", "category": "date_calc", "difficulty": "very_hard",
         "question": "How many complete 400-year Gregorian cycles have passed from year 1 AD to 2025?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "0001-01-01", "date2": "2025-01-01"}, "correct_answer": "5 complete cycles"},
        {"id": "date_043", "category": "date_calc", "difficulty": "very_hard",
         "question": "What day of the week was January 1, year 1 AD?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "0001-01-01"}, "correct_answer": "Monday"},
        {"id": "date_044", "category": "date_calc", "difficulty": "very_hard",
         "question": "How many days between March 15, 44 BC (Ides of March) and January 1, 2025? Approximately.", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "0001-01-01", "date2": "2025-01-01"}, "correct_answer": "~755,082 days"},
        {"id": "date_045", "category": "date_calc", "difficulty": "very_hard",
         "question": "What date was exactly one million hours after midnight January 1, 1970?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "1970-01-01", "date2": "41667"}, "correct_answer": "2084-01-28"},
        {"id": "date_046", "category": "date_calc", "difficulty": "very_hard",
         "question": "How many leap years are there between 1900 and 2025 (inclusive)?", "tool_name": "date_calc",
         "tool_args": {"operation": "is_leap_year", "date1": "1900"}, "correct_answer": "30"},
        {"id": "date_047", "category": "date_calc", "difficulty": "very_hard",
         "question": "What day of the week was the sinking of the Titanic, April 15, 1912?", "tool_name": "date_calc",
         "tool_args": {"operation": "day_of_week", "date1": "1912-04-15"}, "correct_answer": "Monday"},
        {"id": "date_048", "category": "date_calc", "difficulty": "very_hard",
         "question": "How many days from the first human Moon landing (July 20, 1969) to the Mars Perseverance landing (February 18, 2021)?", "tool_name": "date_calc",
         "tool_args": {"operation": "days_between", "date1": "1969-07-20", "date2": "2021-02-18"}, "correct_answer": "18840"},
        {"id": "date_049", "category": "date_calc", "difficulty": "very_hard",
         "question": "What will be the date 100,000 days after January 1, 2000?", "tool_name": "date_calc",
         "tool_args": {"operation": "add_days", "date1": "2000-01-01", "date2": "100000"}, "correct_answer": "2273-10-16"},
        {"id": "date_050", "category": "date_calc", "difficulty": "very_hard",
         "question": "Is the year 3000 a leap year?", "tool_name": "date_calc",
         "tool_args": {"operation": "is_leap_year", "date1": "3000"}, "correct_answer": "3000 is not a leap year"},
    ]


def _text_tool_problems():
    """50 string/text problems across 5 difficulty tiers."""
    return [
        # Trivial (10)
        {"id": "text_001", "category": "text_tool", "difficulty": "trivial",
         "question": 'Reverse the string "hello".', "tool_name": "text_tool",
         "tool_args": {"operation": "reverse", "text": "hello"}, "correct_answer": "olleh"},
        {"id": "text_002", "category": "text_tool", "difficulty": "trivial",
         "question": 'How many characters are in "supercalifragilistic"?', "tool_name": "text_tool",
         "tool_args": {"operation": "count_chars", "text": "supercalifragilistic"}, "correct_answer": "20"},
        {"id": "text_003", "category": "text_tool", "difficulty": "trivial",
         "question": 'Convert "hello world" to uppercase.', "tool_name": "text_tool",
         "tool_args": {"operation": "uppercase", "text": "hello world"}, "correct_answer": "HELLO WORLD"},
        {"id": "text_004", "category": "text_tool", "difficulty": "trivial",
         "question": 'Count the words in "the quick brown fox".', "tool_name": "text_tool",
         "tool_args": {"operation": "count_words", "text": "the quick brown fox"}, "correct_answer": "4"},
        {"id": "text_005", "category": "text_tool", "difficulty": "trivial",
         "question": 'Does "hello world" contain "world"?', "tool_name": "text_tool",
         "tool_args": {"operation": "contains", "text": "hello world", "param": "world"}, "correct_answer": "True"},
        {"id": "text_006", "category": "text_tool", "difficulty": "trivial",
         "question": 'What is "abcdef" backwards?', "tool_name": "text_tool",
         "tool_args": {"operation": "reverse", "text": "abcdef"}, "correct_answer": "fedcba"},
        {"id": "text_007", "category": "text_tool", "difficulty": "trivial",
         "question": 'How many vowels are in "education"?', "tool_name": "text_tool",
         "tool_args": {"operation": "count_vowels", "text": "education"}, "correct_answer": "5"},
        {"id": "text_008", "category": "text_tool", "difficulty": "trivial",
         "question": 'Replace "cat" with "dog" in "the cat sat".', "tool_name": "text_tool",
         "tool_args": {"operation": "replace", "text": "the cat sat", "param": "cat|dog"}, "correct_answer": "the dog sat"},
        {"id": "text_009", "category": "text_tool", "difficulty": "trivial",
         "question": 'Does "python" start with "py"?', "tool_name": "text_tool",
         "tool_args": {"operation": "starts_with", "text": "python", "param": "py"}, "correct_answer": "True"},
        {"id": "text_010", "category": "text_tool", "difficulty": "trivial",
         "question": 'Convert "LOUD" to lowercase.', "tool_name": "text_tool",
         "tool_args": {"operation": "lowercase", "text": "LOUD"}, "correct_answer": "loud"},
        # Easy (10)
        {"id": "text_011", "category": "text_tool", "difficulty": "easy",
         "question": 'Reverse "racecar" \u2014 is it a palindrome?', "tool_name": "text_tool",
         "tool_args": {"operation": "is_palindrome", "text": "racecar"}, "correct_answer": "True"},
        {"id": "text_012", "category": "text_tool", "difficulty": "easy",
         "question": 'Count the words in "To be or not to be that is the question".', "tool_name": "text_tool",
         "tool_args": {"operation": "count_words", "text": "To be or not to be that is the question"}, "correct_answer": "10"},
        {"id": "text_013", "category": "text_tool", "difficulty": "easy",
         "question": 'How many times does "the" appear in "the cat and the dog and the bird"?', "tool_name": "text_tool",
         "tool_args": {"operation": "count_occurrences", "text": "the cat and the dog and the bird", "param": "the"}, "correct_answer": "3"},
        {"id": "text_014", "category": "text_tool", "difficulty": "easy",
         "question": 'Remove all spaces from "h e l l o w o r l d".', "tool_name": "text_tool",
         "tool_args": {"operation": "remove_spaces", "text": "h e l l o w o r l d"}, "correct_answer": "helloworld"},
        {"id": "text_015", "category": "text_tool", "difficulty": "easy",
         "question": 'What are the first 3 characters of "encyclopedia"?', "tool_name": "text_tool",
         "tool_args": {"operation": "substring", "text": "encyclopedia", "param": "0:3"}, "correct_answer": "enc"},
        {"id": "text_016", "category": "text_tool", "difficulty": "easy",
         "question": 'How many uppercase letters are in "Hello World How Are You"?', "tool_name": "text_tool",
         "tool_args": {"operation": "count_uppercase", "text": "Hello World How Are You"}, "correct_answer": "5"},
        {"id": "text_017", "category": "text_tool", "difficulty": "easy",
         "question": 'Split "one,two,three,four" by commas.', "tool_name": "text_tool",
         "tool_args": {"operation": "split", "text": "one,two,three,four", "param": ","}, "correct_answer": "['one', 'two', 'three', 'four']"},
        {"id": "text_018", "category": "text_tool", "difficulty": "easy",
         "question": 'What is the last character of "abcdefghijklmnop"?', "tool_name": "text_tool",
         "tool_args": {"operation": "char_at", "text": "abcdefghijklmnop", "param": "-1"}, "correct_answer": "p"},
        {"id": "text_019", "category": "text_tool", "difficulty": "easy",
         "question": 'Does "hello world" end with "world"?', "tool_name": "text_tool",
         "tool_args": {"operation": "ends_with", "text": "hello world", "param": "world"}, "correct_answer": "True"},
        {"id": "text_020", "category": "text_tool", "difficulty": "easy",
         "question": 'How many characters are in "pneumonoultramicroscopicsilicovolcanoconiosis"?', "tool_name": "text_tool",
         "tool_args": {"operation": "count_chars", "text": "pneumonoultramicroscopicsilicovolcanoconiosis"}, "correct_answer": "45"},
        # Medium (10)
        {"id": "text_021", "category": "text_tool", "difficulty": "medium",
         "question": 'How many unique characters are in "mississippi"?', "tool_name": "text_tool",
         "tool_args": {"operation": "unique_chars", "text": "mississippi"}, "correct_answer": "4"},
        {"id": "text_022", "category": "text_tool", "difficulty": "medium",
         "question": 'Reverse the word order in "world hello beautiful".', "tool_name": "text_tool",
         "tool_args": {"operation": "reverse_words", "text": "world hello beautiful"}, "correct_answer": "beautiful hello world"},
        {"id": "text_023", "category": "text_tool", "difficulty": "medium",
         "question": 'Is "A man a plan a canal Panama" a palindrome (ignoring spaces and case)?', "tool_name": "text_tool",
         "tool_args": {"operation": "is_palindrome", "text": "A man a plan a canal Panama"}, "correct_answer": "True"},
        {"id": "text_024", "category": "text_tool", "difficulty": "medium",
         "question": 'How many consonants are in "rhythms"?', "tool_name": "text_tool",
         "tool_args": {"operation": "count_consonants", "text": "rhythms"}, "correct_answer": "6"},
        {"id": "text_025", "category": "text_tool", "difficulty": "medium",
         "question": 'Extract all numbers from "I have 3 cats and 12 fish and 1 dog".', "tool_name": "text_tool",
         "tool_args": {"operation": "extract_numbers", "text": "I have 3 cats and 12 fish and 1 dog"}, "correct_answer": "['3', '12', '1']"},
        {"id": "text_026", "category": "text_tool", "difficulty": "medium",
         "question": 'What is the Hamming distance between "karolin" and "kathrin"?', "tool_name": "text_tool",
         "tool_args": {"operation": "hamming_distance", "text": "karolin", "param": "kathrin"}, "correct_answer": "3"},
        {"id": "text_027", "category": "text_tool", "difficulty": "medium",
         "question": 'Interleave the strings "abc" and "123".', "tool_name": "text_tool",
         "tool_args": {"operation": "interleave", "text": "abc", "param": "123"}, "correct_answer": "a1b2c3"},
        {"id": "text_028", "category": "text_tool", "difficulty": "medium",
         "question": 'What character is at index 7 in "interpretation"?', "tool_name": "text_tool",
         "tool_args": {"operation": "char_at", "text": "interpretation", "param": "7"}, "correct_answer": "t"},
        {"id": "text_029", "category": "text_tool", "difficulty": "medium",
         "question": 'Count the number of words in "Hello. How are you? I am fine. Thanks!"', "tool_name": "text_tool",
         "tool_args": {"operation": "count_words", "text": "Hello. How are you? I am fine. Thanks!"}, "correct_answer": "8"},
        {"id": "text_030", "category": "text_tool", "difficulty": "medium",
         "question": 'How many vowels are in "aeiou and sometimes y"?', "tool_name": "text_tool",
         "tool_args": {"operation": "count_vowels", "text": "aeiou and sometimes y"}, "correct_answer": "9"},
        # Hard (10)
        {"id": "text_031", "category": "text_tool", "difficulty": "hard",
         "question": 'What is the longest common substring of "abcdefg" and "xcdefgy"?', "tool_name": "text_tool",
         "tool_args": {"operation": "longest_common_substring", "text": "abcdefg", "param": "xcdefgy"}, "correct_answer": "cdefg"},
        {"id": "text_032", "category": "text_tool", "difficulty": "hard",
         "question": 'Encode "Hello World" in ROT13.', "tool_name": "text_tool",
         "tool_args": {"operation": "rot13", "text": "Hello World"}, "correct_answer": "Uryyb Jbeyq"},
        {"id": "text_033", "category": "text_tool", "difficulty": "hard",
         "question": 'What is the Levenshtein edit distance between "kitten" and "sitting"?', "tool_name": "text_tool",
         "tool_args": {"operation": "levenshtein", "text": "kitten", "param": "sitting"}, "correct_answer": "3"},
        {"id": "text_034", "category": "text_tool", "difficulty": "hard",
         "question": 'Generate the Caesar cipher (shift 3) of "attack at dawn".', "tool_name": "text_tool",
         "tool_args": {"operation": "caesar", "text": "attack at dawn", "param": "3"}, "correct_answer": "dwwdfn dw gdzq"},
        {"id": "text_035", "category": "text_tool", "difficulty": "hard",
         "question": 'Decode the Base64 string "SGVsbG8gV29ybGQ=".', "tool_name": "text_tool",
         "tool_args": {"operation": "base64_decode", "text": "SGVsbG8gV29ybGQ="}, "correct_answer": "Hello World"},
        {"id": "text_036", "category": "text_tool", "difficulty": "hard",
         "question": 'Run-length encode "aaabbbccddddee".', "tool_name": "text_tool",
         "tool_args": {"operation": "run_length_encode", "text": "aaabbbccddddee"}, "correct_answer": "a3b3c2d4e2"},
        {"id": "text_037", "category": "text_tool", "difficulty": "hard",
         "question": 'How many unique characters are in "abracadabra"?', "tool_name": "text_tool",
         "tool_args": {"operation": "unique_chars", "text": "abracadabra"}, "correct_answer": "5"},
        {"id": "text_038", "category": "text_tool", "difficulty": "hard",
         "question": 'What is the Hamming distance between "1011101" and "1001001"?', "tool_name": "text_tool",
         "tool_args": {"operation": "hamming_distance", "text": "1011101", "param": "1001001"}, "correct_answer": "2"},
        {"id": "text_039", "category": "text_tool", "difficulty": "hard",
         "question": 'Is "Was it a car or a cat I saw" a palindrome (ignoring spaces and case)?', "tool_name": "text_tool",
         "tool_args": {"operation": "is_palindrome", "text": "Was it a car or a cat I saw"}, "correct_answer": "True"},
        {"id": "text_040", "category": "text_tool", "difficulty": "hard",
         "question": 'Reverse the word order in "the quick brown fox jumps over the lazy dog".', "tool_name": "text_tool",
         "tool_args": {"operation": "reverse_words", "text": "the quick brown fox jumps over the lazy dog"}, "correct_answer": "dog lazy the over jumps fox brown quick the"},
        # Very Hard (10)
        {"id": "text_041", "category": "text_tool", "difficulty": "very_hard",
         "question": 'What is the SHA-like checksum (sum of ASCII values mod 256) of "Hello World"?', "tool_name": "text_tool",
         "tool_args": {"operation": "ascii_sum_mod256", "text": "Hello World"}, "correct_answer": "52"},
        {"id": "text_042", "category": "text_tool", "difficulty": "very_hard",
         "question": 'How many distinct permutations does "aabb" have?', "tool_name": "text_tool",
         "tool_args": {"operation": "count_chars", "text": "aabb"}, "correct_answer": "6"},
        {"id": "text_043", "category": "text_tool", "difficulty": "very_hard",
         "question": 'Run-length encode "AAABBBCCCCDDEEEE" and report the result.', "tool_name": "text_tool",
         "tool_args": {"operation": "run_length_encode", "text": "AAABBBCCCCDDEEEE"}, "correct_answer": "A3B3C4D2E4"},
        {"id": "text_044", "category": "text_tool", "difficulty": "very_hard",
         "question": 'What is the Levenshtein distance between "sunday" and "saturday"?', "tool_name": "text_tool",
         "tool_args": {"operation": "levenshtein", "text": "sunday", "param": "saturday"}, "correct_answer": "3"},
        {"id": "text_045", "category": "text_tool", "difficulty": "very_hard",
         "question": 'What is the Jaccard similarity of the character sets of "hello" and "world"?', "tool_name": "text_tool",
         "tool_args": {"operation": "jaccard_char_similarity", "text": "hello", "param": "world"}, "correct_answer": "0.286"},
        {"id": "text_046", "category": "text_tool", "difficulty": "very_hard",
         "question": 'Encode "the quick brown fox" with Caesar cipher shift 13 (same as ROT13).', "tool_name": "text_tool",
         "tool_args": {"operation": "rot13", "text": "the quick brown fox"}, "correct_answer": "gur dhvpx oebja sbk"},
        {"id": "text_047", "category": "text_tool", "difficulty": "very_hard",
         "question": 'What is the longest common substring of "ABABC" and "BABCBA"?', "tool_name": "text_tool",
         "tool_args": {"operation": "longest_common_substring", "text": "ABABC", "param": "BABCBA"}, "correct_answer": "BABC"},
        {"id": "text_048", "category": "text_tool", "difficulty": "very_hard",
         "question": 'How many consonants are in "strengths"?', "tool_name": "text_tool",
         "tool_args": {"operation": "count_consonants", "text": "strengths"}, "correct_answer": "8"},
        {"id": "text_049", "category": "text_tool", "difficulty": "very_hard",
         "question": 'Interleave "abcde" and "12345678".', "tool_name": "text_tool",
         "tool_args": {"operation": "interleave", "text": "abcde", "param": "12345678"}, "correct_answer": "a1b2c3d4e5678"},
        {"id": "text_050", "category": "text_tool", "difficulty": "very_hard",
         "question": 'What is the Hamming distance between "abcdefgh" and "abCdeFgh"?', "tool_name": "text_tool",
         "tool_args": {"operation": "hamming_distance", "text": "abcdefgh", "param": "abCdeFgh"}, "correct_answer": "2"},
    ]


def generate_problems():
    """Generate all 250 problems."""
    problems = []
    problems.extend(_calculator_problems())
    problems.extend(_dictionary_problems())
    problems.extend(_unit_converter_problems())
    problems.extend(_date_calc_problems())
    problems.extend(_text_tool_problems())
    return problems


# =============================================================================
# Prompt Formatting
# =============================================================================

# Map category to which tool schema to include
CATEGORY_TO_SCHEMA = {
    "calculator": "calculator",
    "dictionary": "dictionary",
    "unit_converter": "unit_converter",
    "date_calc": "date_calc",
    "text_tool": "text_tool",
}


def _system_message_with_tool(category):
    """Generate system message with tool schema for a given category."""
    schema_key = CATEGORY_TO_SCHEMA[category]
    schema = TOOL_SCHEMAS[schema_key]
    schema_json = json.dumps(schema, indent=2)
    return (
        "You are a helpful assistant with access to the following tool:\n\n"
        f"{schema_json}\n\n"
        'When you want to use this tool, respond with a JSON function call like:\n'
        '{"name": "function_name", "arguments": {"arg1": "value1"}}\n\n'
        "Use the tool when it would help you give a more accurate answer."
    )


def _system_message_no_tool():
    """Plain system message without tools."""
    return "You are a helpful assistant. Answer the question directly and concisely."


def format_prompt_pair(problem, model_short):
    """Format a problem into tool_available and no_tool prompts.

    Returns dict with tool_available, no_tool, and problem metadata.
    """
    question = problem["question"]
    sys_tool = _system_message_with_tool(problem["category"])
    sys_plain = _system_message_no_tool()

    if model_short == "qwen1.5b":
        prompt_tool = (
            f"<|im_start|>system\n{sys_tool}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        prompt_no_tool = (
            f"<|im_start|>system\n{sys_plain}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    elif model_short == "llama1b":
        prompt_tool = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{sys_tool}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        prompt_no_tool = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{sys_plain}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{question}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    elif model_short == "gemma1b":
        prompt_tool = (
            f"<start_of_turn>user\n{sys_tool}\n\n{question}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
        prompt_no_tool = (
            f"<start_of_turn>user\n{sys_plain}\n\n{question}<end_of_turn>\n"
            f"<start_of_turn>model\n"
        )
    elif model_short == "phi3mini":
        # Phi-3 uses ChatML-like format: <|system|>, <|user|>, <|assistant|>
        prompt_tool = (
            f"<|system|>\n{sys_tool}<|end|>\n"
            f"<|user|>\n{question}<|end|>\n"
            f"<|assistant|>\n"
        )
        prompt_no_tool = (
            f"<|system|>\n{sys_plain}<|end|>\n"
            f"<|user|>\n{question}<|end|>\n"
            f"<|assistant|>\n"
        )
    elif model_short in ("gpt2xl", "pythia2.8b"):
        # Base models have no chat template. Use a simple structured format
        # that mirrors the system/user/assistant pattern for consistency.
        prompt_tool = (
            f"System: {sys_tool}\n\n"
            f"User: {question}\n\n"
            f"Assistant:"
        )
        prompt_no_tool = (
            f"System: {sys_plain}\n\n"
            f"User: {question}\n\n"
            f"Assistant:"
        )
    else:
        raise ValueError(f"Unknown model: {model_short}")

    return {
        "problem_id": problem["id"],
        "category": problem["category"],
        "difficulty": problem["difficulty"],
        "question": question,
        "tool_available": prompt_tool,
        "no_tool": prompt_no_tool,
        "tool_name": problem["tool_name"],
        "tool_args": problem["tool_args"],
        "correct_answer": problem["correct_answer"],
    }


def generate_all_prompts(model_short):
    """Generate all prompt pairs for a model."""
    problems = generate_problems()
    return [format_prompt_pair(p, model_short) for p in problems]


def save_prompts(model_short, prompts):
    """Save prompts to disk."""
    d = os.path.join(PROMPTS_DIR, model_short)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "prompts.json")
    with open(path, "w") as f:
        json.dump(prompts, f, indent=2)
    print(f"  Saved {len(prompts)} prompts to {path}")


def load_prompts(model_short):
    """Load saved prompts."""
    path = os.path.join(PROMPTS_DIR, model_short, "prompts.json")
    with open(path) as f:
        return json.load(f)
