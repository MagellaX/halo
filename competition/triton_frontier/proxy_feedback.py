"""Public CPU interpreter feedback for kernel revision trajectories."""

from __future__ import annotations


def format_proxy_feedback(probe: dict, detailed: bool = False) -> str:
    row = probe["results"][0]
    if not probe["session_ok"]:
        feedback = "The CPU test could not run. Its result is unknown. Keep working on the kernel."
    elif row["passed"]:
        feedback = ("The CPU test passed. Check the kernel for correctness on other shapes "
                    "and improve its GPU speed if you can.")
    else:
        reason = (row["error"] or "The output differed from the reference")[:500]
        diagnostics = row.get("diagnostics") if detailed else None
        if diagnostics and diagnostics["kind"] == "shape":
            reason = (f"expected output shape {diagnostics['expected_shape']}, "
                      f"got {diagnostics['actual_shape']}")
        elif diagnostics and diagnostics["kind"] == "dtype":
            reason = (f"expected output dtype {diagnostics['expected_dtype']}, "
                      f"got {diagnostics['actual_dtype']}")
        elif diagnostics and diagnostics["kind"] == "values":
            reason = (f"at index {diagnostics['worst_fail_index']}, expected "
                      f"{diagnostics['expected']}, got {diagnostics['actual']}; "
                      f"max absolute error {diagnostics['max_abs_error']}, "
                      f"max relative error {diagnostics['max_relative_error']}")
        reason = reason[:500]
        feedback = f"The CPU test failed on shape {probe['test']}: {reason}. Revise the kernel."
    return feedback + " Reply with the complete Python file defining `custom_kernel(data)`."
