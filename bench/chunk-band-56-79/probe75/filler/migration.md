Migrations run in one transaction and record their identifier before the transaction commits.
A half-applied migration is the one state nobody can reason about, so it is refused at startup
rather than repaired at query time.
