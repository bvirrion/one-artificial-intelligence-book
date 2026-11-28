.PHONY: all clean distclean venv test-code test-fast reproduce figdata gates

PY := .venv/bin/python
CH ?=

all:
	latexmk

venv:
	# --without-pip: Debian/Ubuntu system pythons often lack ensurepip; the
	# outer pip installs into the venv with --python instead.
	test -x $(PY) || python3 -m venv --without-pip .venv
	# Exact versions: an unpinned install gave CI other digits than figdata/.
	python3 -m pip --python $(PY) -q install -r requirements.txt
	# `import lab` works from any chapter directory: the running project lives in code/lab.
	echo "$(CURDIR)/code" > "$$($(PY) -c 'import site; print(site.getsitepackages()[0])')/one_ai_book.pth"

# make test-code                      -> everything
# make test-code CH=language-models/07-causal-self-attention  -> one chapter
test-code:
	tools/test_code.sh $(CH)

# Without the `reference` tests (the book's exact printed numbers): what CI runs.
test-fast:
	OAI_TESTS=fast tools/test_code.sh $(CH)

# Everything, then every chart CSV regenerated with no diff: the full check, on the machine that wrote them.
reproduce:
	tools/test_code.sh $(CH)
	tools/figdata.sh $(CH)
	.venv/bin/python tools/check_figdata.py

# Regenerate every chart CSV under figdata/ from its script.
figdata:
	tools/figdata.sh $(CH)

# make gates                 -> every written book
# make gates BOOK=language-models   -> one book
BOOK ?= mathematics classical-ml deep-learning reinforcement-learning language-models pretraining distributed post-training inference evaluation agents alignment safeguards industry generative-images generative-media vision-robotics-science production-ml interviews-1 hardware interviews-2 interviews-3
gates:
	for b in $(BOOK); do tools/gates.sh book $$b || exit 1; done

clean:
	latexmk -c

distclean:
	latexmk -C
	rm -rf build
