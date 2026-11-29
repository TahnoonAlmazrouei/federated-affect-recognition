#!/usr/bin/env bash
# Run from the repo root BEFORE `git push`. Prints WARN lines for anything risky.
bad=0
warn() { echo "WARN: $*"; bad=1; }

echo "1. Files over 50 MB (GitHub refuses 100 MB):"
big=$(git ls-files -z | xargs -0 du -k 2>/dev/null | awk '$1 > 51200 {print $2}')
[ -n "$big" ] && { echo "$big"; warn "large files found, add to .gitignore or use a Release"; }

echo "2. Data, weights and videos that must not be committed:"
bad_files=$(git ls-files | grep -i -E '\.(csv|pt|pth|onnx|npy|npz|tar|gz|mp4|avi|mov)$|^data/|^results|^deploy/')
[ -n "$bad_files" ] && { echo "$bad_files"; warn "tracked files above should not be in git"; }

echo "3. Possible secrets, e-mail addresses and tokens in tracked files:"
hits=$(git ls-files -z | xargs -0 grep -I -n -E '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|"key"[[:space:]]*:|password' 2>/dev/null | grep -v -E 'noreply@|LICENSE')
[ -n "$hits" ] && { echo "$hits"; warn "check each line above"; }

echo "4. Student IDs (9-digit numbers starting 20) in tracked files:"
ids=$(git ls-files -z | xargs -0 grep -I -n -E '\b20[0-9]{7}\b' 2>/dev/null)
[ -n "$ids" ] && { echo "$ids"; warn "remove student IDs from public files"; }

echo "5. Images (check none shows a person's face):"
git ls-files | grep -i -E '\.(png|jpg|jpeg|gif)$'

echo "6. Python files compile:"
python3 -m compileall -q fedfer demo run_all.py make_paper_figs.py && echo "   ok" || warn "syntax error"

[ $bad -eq 0 ] && echo "PREFLIGHT OK" || echo "PREFLIGHT: fix the WARN lines first"
exit $bad
