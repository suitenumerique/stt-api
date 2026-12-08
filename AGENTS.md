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

Explain why the change was made.
```

- Use the exact emoji from the [Gitmoji catalog](https://gitmoji.dev/),
  including any variation selector. Put `(` immediately after the emoji and
  one space after `)`.
- Use component scopes such as `backend`, `frontend`, `mobile`, `audio-extractor`,
  `ci`, `docker`, `dev`, or `chart`. Join multiple scopes with `/`.
- Start the subject with a lowercase ASCII letter. Keep the full title to 72
  characters and omit trailing punctuation and the word `WIP`.
- Leave a blank line after the title. Write a body of at least 20 characters
  explaining why the change was made. Wrap body lines at 80 characters.
- Keep tabs and trailing whitespace out of commit messages.
- Sign commits (`-S`) and include a sign-off (`--signoff`).
- Keep each commit focused on one concern, including its tests and documentation.
- Fold fixup and squash commits into their target commits before opening or
  updating a pull request. Run `gitlint --commits origin/main..HEAD` locally,
  substituting the pull request's base branch when it differs.
