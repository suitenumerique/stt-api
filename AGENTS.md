# Agent instructions

## Code readability and documentation

- Use clear names and straightforward control flow. Simplify code that needs a
  long explanation, then document the constraints that remain.
- Add or update docstrings or JSDoc for new or changed APIs with non-obvious
  contracts. Describe relevant preconditions, return values, side effects,
  ownership, and failure behavior.
- Add comments where the reason for the code is hard to infer. In particular,
  explain ordering and concurrency guarantees, recovery and compatibility
  constraints, workarounds, and protocol constants. Put each comment next to
  the code it explains.
- Review changed code for missing or stale documentation before finishing.
  Prefer comments that explain why a decision matters over comments that
  repeat the code.

## Git conventions

```text
<gitmoji>(scope) lowercase title

Mandatory description explaining why.
```

- No space between the emoji and `(`; one space after `)`.
- Use component scopes such as `backend`, `frontend`, `mobile`, `audio-extractor`,
  `ci`, `docker`, `dev`, or `chart`. Join multiple scopes with `/`.
- Sign commits (`-S`) and include a sign-off (`--signoff`).
- Keep each commit focused on one concern, including its tests and documentation.
