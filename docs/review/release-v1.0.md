# Release v1.0: commands (W5-13)

**Done on 2026-12-07** as `v1.0.1` (see the end of this note). The preconditions were:
1. the two proofreading passes (W5-11) are logged (done, `docs/review/proofreading-w5-11.md`);
2. the partner review of the compiled report is confirmed (done, user);
3. `python -m pytest -q` and `python scripts/check_report_numbers.py` pass on the final commit;
4. the user has decided on the Chicago snapshot (audit 5, §7): kept private, given on request.

## Branch situation (checked 2026-12-07)
- `origin/main` is the GitHub default branch. It holds one commit, `f0f63f3` "Initial commit" (the LICENSE only), and shares **no history** with our work.
- The local `main` (`1fbb327`) is stale: it was never pushed and predates the history rewrite. Its commits are kept in `backup/before-coauthor-removal`. Do not release from it.
- `master` = `origin/master` (`939b90a`) is an ancestor of `feature/clean-test`.
- `feature/clean-test` is not on the remote yet.

So the release merges `feature/clean-test` into `origin/main` with `--allow-unrelated-histories`. This was tested in a scratch clone: the merge has no conflict, the result differs from `feature/clean-test` only by the added `LICENSE`, and pushing it to `main` is a fast-forward (**no force-push**).

## Commands
```
git switch feature/clean-test
git status                      # must be clean
git push -u origin feature/clean-test
git fetch origin
git switch -c release-v1.0 origin/main
git merge --allow-unrelated-histories --no-ff feature/clean-test -m "Release v1.0: Control Tower final report and code"
python -m pytest -q
python scripts/check_report_numbers.py
git tag -a v1.0 -m "Control Tower v1.0 (COMP 5116 final)"
git push origin release-v1.0:main
git push origin v1.0
```

Optional, afterwards:
- realign the local `main`: `git switch main` then `git reset --hard origin/main` (its old commits stay in `backup/before-coauthor-removal`);
- fast-forward `master` too: `git push origin feature/clean-test:master`.

**Alternative:** release on `master` only (`git push origin feature/clean-test:master`, then tag). This is a plain fast-forward, but `main` stays the GitHub default branch with only the LICENSE.

No commit message carries a Co-Authored-By line.

## What was run (2026-12-07)
- `v1.0` had already been tagged and pushed on `98c3800`, before W5-1 and W5-11. It was kept as it is.
- The final version was released as **`v1.0.1`**, following the commands above with `v1.0.1` in place of `v1.0`.
- The first `v1.0.1` tag was created before the merge had gone through, while Word still held the schedule `.docx` open. It pointed at the LICENSE-only commit, so it was deleted and created again on the merge commit.
- **Result:** `origin/main` = tag `v1.0.1` = `a0651b7`. No force-push was used.
