#!/usr/bin/env bash
# Quality gates (WRITING_AN_AI_BOOK.md; WRITING_A_QUANT_BOOK.md in ../one-quant-book section 7).
#   tools/gates.sh chapter <slug>/<NN-chapter>   per-chapter gates (no LaTeX build)
#   tools/gates.sh sources <slug>/<NN-chapter>   dated boxes <-> ledger, ledger rows complete
#   tools/gates.sh firms   <slug>/<NN-chapter>   named-firm lines <-> ledger
#   tools/gates.sh log [slug]                    0 errors / 0 undefined / 0 overfull (default: every book)
#   tools/gates.sh book <slug>                   all of the above over every chapter + book-level checks
set -uo pipefail
cd "$(dirname "$0")/.."
# slug -> book number; the entry file is found from the number.
declare -A BOOKNO=([mathematics]=1 [classical-ml]=2 [deep-learning]=3 [reinforcement-learning]=4 [language-models]=5 [pretraining]=6 [distributed]=8 [post-training]=9 [inference]=10 [evaluation]=11 [agents]=16 [alignment]=17 [safeguards]=18 [industry]=19 [generative-images]=12 [generative-media]=13 [vision-robotics-science]=14 [production-ml]=15 [interviews-1]=20 [hardware]=7 [interviews-2]=21 [interviews-3]=22)
entry(){ local f; for f in one_ai_book_"$(printf %02d "${BOOKNO[$1]}")"_*.tex; do echo "${f%.tex}"; return; done; }
fail=0
bad(){ echo "  FAIL: $*"; fail=1; }

sources(){ local ch="$1" C="parts/$1.tex" Ld="sources/$1.md"
  [ -f "$Ld" ] || { bad "no ledger $Ld"; return; }
  # every dated box label is cited in the ledger
  grep -o 'label{dat:[^}]*}' "$C" | sed 's/label{//;s/}//' | while read -r d; do
    grep -qF "$d" "$Ld" || echo "  FAIL: dated box $d has no ledger row"; done | tee /tmp/.g$$ ; [ -s /tmp/.g$$ ] && fail=1
  # every dated box has a dat: label
  local nb nl; nb=$(grep -c 'begin{dated}' "$C"); nl=$(grep -c 'label{dat:' "$C")
  [ "$nb" = "$nl" ] || bad "$nb dated boxes but $nl dat: labels in $C"
  # every ledger fact row (starts with '| F') has a URL and an access date
  awk -F'|' '/^\| *F[0-9]+/{ if ($0 !~ /https?:\/\//) print "  FAIL: no URL: " $2; if ($0 !~ /20[0-9][0-9]-[01][0-9]-[0-3][0-9]/) print "  FAIL: no access date: " $2 }' "$Ld" | tee /tmp/.g$$; [ -s /tmp/.g$$ ] && fail=1
  rm -f /tmp/.g$$
  echo "  sources: $(grep -c '^| *F[0-9]' "$Ld") ledger rows, $nb dated boxes"
}

firms(){ local C="parts/$1.tex" S="parts/${1%/*}/solutions/${1##*/}.tex" Ld="sources/$1.md"
  [ -f tools/firm_names.txt ] || return 0
  while IFS= read -r name; do
    case "$name" in ''|'#'*) continue;; esac
    # -w: whole words only ("Virtu" must not fire on "Virtual")
    if grep -qwF -- "$name" "$C" "$S" 2>/dev/null; then
      grep -qF -- "$name" "$Ld" 2>/dev/null || bad "'$name' named in ${1} but absent from its ledger"
    fi
  done < tools/firm_names.txt
}

chapter(){ local ch="$1" C="parts/$1.tex" S="parts/${1%/*}/solutions/${1##*/}.tex"
  echo "== $ch"
  [ -f "$C" ] && [ -f "$S" ] || { bad "missing $C or $S"; return; }
  d=$(diff <(grep -o 'label{\(exo\|pb\|iq\):[^}]*}' "$C" | sed 's/label{//;s/}//') \
           <(grep -o 'begin{solution}{[^}]*}' "$S" | sed 's/begin{solution}{//;s/}//'))
  [ -z "$d" ] || { bad "exercise/solution mismatch"; echo "$d" | sed 's/^/    /'; }
  q=$(cat "$C" "$S" | grep -c '"'); [ "$q" = 0 ] || bad "$q lines with straight quotes"
  o=$(grep -o '``' "$C" "$S" | wc -l); c=$(grep -o "''" "$C" "$S" | wc -l); [ "$o" = "$c" ] || bad "quote balance: $o open, $c close"
  grep -n '\.\.\.' "$C" "$S" | grep -v '\\dots\|\\foreach' && bad "drafty ..."
  grep -n 'begin{lstlisting}' "$C" "$S" && bad "inline lstlisting"
  grep -n 'end{[a-z]*>' "$C" "$S" && bad "\\end{...> typo"
  grep -n 'omterm' "$C" "$S" >/dev/null; true
  e=$(grep -c 'begin{exercise}' "$C"); [ "$e" = 8 ] || bad "$e exercises (want 8)"
  s1=$(grep -c 'begin{exercise}\[\$\\star\$\]' "$C"); s2=$(grep -c 'begin{exercise}\[\$\\star\\star\$\]' "$C"); s3=$(grep -c 'begin{exercise}\[\$\\star\\star\\star\$\]' "$C")
  [ "$s1/$s2/$s3" = "3/3/2" ] || bad "star ramp $s1/$s2/$s3 (want 3/3/2)"
  p=$(grep -c 'begin{problem}' "$C"); [ "$p" = 1 ] || bad "$p weekend problems (want 1)"
  i=$(grep -c 'begin{interviewq}' "$C"); { [ "$i" -ge 5 ] && [ "$i" -le 8 ]; } || bad "$i interview questions (want 5-8)"
  grep -q 'begin{omsources}' "$C" || bad "no omsources"
  t="code/$ch/tests/test_solutions.py"; [ -f "$t" ] || bad "no $t"
  [ -f "code/$ch/tests/test_behaviour.py" ] || bad "no code/$ch/tests/test_behaviour.py"
  [ -f "code/$ch/tests/test_prose_numbers.py" ] || bad "no code/$ch/tests/test_prose_numbers.py"
  .venv/bin/python tools/check_chapter.py "$ch" || fail=1
  sources "$ch"; firms "$ch"
  echo "  lines: body $(wc -l < "$C"), solutions $(wc -l < "$S"); figures $(grep -c 'begin{omfigure}' "$C"); listings $(grep -c 'omcode{' "$C"); dated $(grep -c 'begin{dated}' "$C")"
}

# tools/gates.sh log [slug]  -- one book's log, or every built book's
log(){ local ents
  if [ -n "${1:-}" ]; then ents=("$(entry "$1")"); else ents=(); for f in one_ai_book_*.tex; do ents+=("${f%.tex}"); done; fi
  for E in "${ents[@]}"; do local L="build/$E.log"
    [ -f "$L" ] || { bad "no log $L"; continue; }
    e=$(grep -c '^!' "$L"); u=$(grep -ci 'undefined' "$L"); o=$(grep -c 'Overfull' "$L")
    echo "== log $E: errors $e / undefined $u / overfull $o"
    [ "$e/$u/$o" = "0/0/0" ] || fail=1
  done
}

case "${1:-}" in
  chapter) chapter "$2";;
  sources) sources "$2";;
  firms) firms "$2";;
  log) log "${2:-}";;
  book)
    # The interview books (20-22) have no lessons: their chapters are checked by tools/check_interview_book.py.
    case "$2" in
      interviews-*) echo "== interview book"
        if [ -f tools/check_interview_book.py ]; then .venv/bin/python tools/check_interview_book.py "$2" || fail=1
        else bad "tools/check_interview_book.py is not ported yet"; fi;;
      *) for f in parts/"$2"/[0-9]*.tex; do chapter "$2/$(basename "${f%.tex}")"; done;;
    esac
    echo "== duplicate labels"; grep -rho 'label{[^}]*}' parts/"$2"/ | sort | uniq -d | sed 's/^/  DUP /' | tee /tmp/.d$$; [ -s /tmp/.d$$ ] && fail=1; rm -f /tmp/.d$$
    echo "== terms defined twice (whole series)"
    # perl -0777: a \emph{…}\index{…} pair may span a line break (46 of Book 1-2's
    # 555 did; a line-based grep missed them all -- found by the Book 3 agent).
    harvest(){ perl -0777 -ne 'while(/\\emph\{([^}]*)\}\s*\\index\{([^}]*)\}/g){($t=$2)=~s/\s+/ /g; print "$t\n"}' parts/*/[0-9]*.tex; }
    nt=$(harvest | wc -l); echo "  $nt definitions harvested over $(ls -d parts/*/ | wc -l) books"
    [ "$nt" -gt 0 ] || bad "harvested no definitions"
    harvest | sort | uniq -d | sed 's/^/  TWICE /' | tee /tmp/.d$$; [ -s /tmp/.d$$ ] && fail=1; rm -f /tmp/.d$$
    echo "== problem numbering"; .venv/bin/python tools/check_problem_numbering.py parts/"$2" || fail=1
    # Two checks test_code.sh runs that the book gate once did not: Book 9 reported GREEN gates with six listings
    # over 40 lines and two exercise files named like modules (verify.py, checks.py), 2026-11-08.
    echo "== listing ranges"; .venv/bin/python tools/check_omcode.py "$2" | sed 's/^/  /' || fail=1
    echo "== module names"; .venv/bin/python tools/check_module_names.py | sed 's/^/  /' || fail=1
    echo "== term links"; .venv/bin/python tools/link_defined_terms.py --book "${BOOKNO[$2]}" --check | tail -1 | grep -q '^CHECK' && echo "  links match the config" || { echo "  STALE links"; fail=1; }
    log "$2";;
  *) sed -n 2,8p "$0"; exit 2;;
esac
[ $fail -eq 0 ] && echo "GATES: GREEN" || { echo "GATES: RED"; exit 1; }
