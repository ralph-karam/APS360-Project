from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from preprocess import clean_ingredients, normalize_ingredient, parse_list_cell


def test_parse_list_cell_from_string():
    assert parse_list_cell("['Eggs', 'Milk']") == ["Eggs", "Milk"]


def test_normalize_ingredient():
    assert normalize_ingredient("Extra-Virgin Olive Oil!") == "extra virgin olive oil"


def test_clean_ingredients_removes_duplicates():
    assert clean_ingredients(["Eggs", "eggs", " Milk "]) == ["eggs", "milk"]
