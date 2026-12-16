# One general-purpose Worker for Main and Planner

The Main Agent and Planner share one general-purpose Worker. The parent
assigns a bounded task and selects its tools at dispatch. A Worker can
research and act in the same run, subject to existing approvals.

## Why

The bundled research roles separated public web access from private context.
Talon no longer relies on restricting Tavily access to prevent disclosure.
Those roles also gave Workers conflicting instructions. A Worker could
receive `execute` for an authorized install while its prompt prohibited
all writes. Routing by role and retrying with another Worker would force
both parents to reconcile those instructions on every dispatch.

## Consequences

Parents decide when to separate tasks and what context to share. Workers
receive the selected tool schemas immediately, so a large selection costs
more context on the first turn. Owners can still define specialized agents.
See the [delegation spec](../worker-delegation.md).
