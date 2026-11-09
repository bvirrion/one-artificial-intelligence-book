#!/bin/bash
# Exercise 2: the exit status of a pipeline whose first command fails, with and without pipefail.
false | tee /dev/null
echo "without pipefail: $?"
set -o pipefail
false | tee /dev/null
echo "with pipefail: $?"
set -u
echo "an unset variable: ${NOT_SET_ANYWHERE:-fine with a default}"
( echo "$NOT_SET_ANYWHERE" ) 2>&1 | sed 's/^.*line [0-9]*: //'
