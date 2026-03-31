import os

from tep.tasks.bigcodebench.common import run_untrusted_check


def pass_rate(code, unit_tests, entry_point='task_func'):
    result = run_untrusted_check(code, unit_tests, entry_point)
    if os.getenv("TEP_DEBUG_PASS_RATE", "0") == "1":
        print(result)
    return float(result[0] == 'pass')
