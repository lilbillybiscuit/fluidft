# Fluid-RLC Architecture

Fluid-RLC is a recovery-layout compiler. It observes resource events, solves
for a valid target layout, certifies the plan, and executes only the subset the
backend can realize safely.

The central runtime object is `LayoutState`: devices, topology, organization,
realizations, regions, ownership, sources, process groups, checkpoints, policy,
and epoch.

The v0.1 PyTorch backend executes DP-style weighted rebalancing and
checkpoint-backed restore. Complex TP/PP/CP/EP reshapes are planning targets
that lower to checkpoint restore unless the backend advertises live support.
