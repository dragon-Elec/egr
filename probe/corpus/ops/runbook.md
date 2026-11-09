# Production incident handbook

If the cluster serves errors, first stabilise, then diagnose. Drain the
faulty node, confirm traffic moved to healthy replicas, and only then
investigate root cause. Rollback takes precedence over heroic fixes
during business hours; the on-call engineer owns that call and logs it
in the incident channel within ten minutes of declaring severity.
