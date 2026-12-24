import os
import re

import pytest

MISC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "misc")


@pytest.mark.parametrize("script", ["convert_eagle", "hdecompose_hydrogen_fractions"])
def test_usage_example(script):
    """
    Check the usage example at the top of the script has the correct name of the
    script, and only uses arguments which exist
    """
    with open(f"{MISC_DIR}/{script}.py") as file:
        source = file.read()
    docstring = source.split('"""')[1]
    assert f"python {script}.py" in docstring
    usage_arguments = set(re.findall(r"--[a-z][\w-]*", docstring))
    script_arguments = set(re.findall(r'"(--[a-z][\w-]*)"', source))
    assert len(usage_arguments) > 0
    assert usage_arguments <= script_arguments
