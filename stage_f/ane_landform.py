#!/usr/bin/env python3
"""Clean-room Apple Neural Engine compute-plan verifier for Stage F Core ML exports."""
from __future__ import annotations


def plan_summary(mlmodel, compute_units=None, verbose=False):
    """Fraction of ops and of Core ML's estimated cost preferred on each device."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(
        mlmodel.get_compiled_model_path(),
        compute_units or ct.ComputeUnit.CPU_AND_NE,
    )
    fn = plan.model_structure.program.functions["main"]
    ops, cost, off = {}, {}, []
    for op in fn.block.operations:
        if op.operator_name == "const":
            continue
        u = plan.get_compute_device_usage_for_mlprogram_operation(op)
        c = plan.get_estimated_cost_for_mlprogram_operation(op)
        d = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "") if u else "none"
        ops[d] = ops.get(d, 0) + 1
        cost[d] = cost.get(d, 0.0) + (c.weight if c else 0.0)
        if d != "NeuralEngine":
            off.append((
                op.operator_name,
                d,
                [type(s).__name__ for s in (u.supported_compute_devices if u else [])],
                round(c.weight, 4) if c else None,
            ))
    n = sum(ops.values()) or 1
    tc = sum(cost.values()) or 1.0
    summary = {
        "ops": ops,
        "ops_ane_pct": 100.0 * ops.get("NeuralEngine", 0) / n,
        "cost_ane_pct": 100.0 * cost.get("NeuralEngine", 0) / tc,
    }
    if verbose:
        summary["off_ane"] = off
    return summary
