# latexmk configuration for the One Artificial Intelligence Book series (pdfLaTeX only).
$pdf_mode = 1;
$out_dir = 'build';
@default_files = (
    'one_ai_book_01_mathematics.tex',
    'one_ai_book_02_classical_ml.tex',
    'one_ai_book_03_deep_learning.tex',
    'one_ai_book_04_reinforcement_learning.tex',
    'one_ai_book_05_language_models.tex',
    'one_ai_book_06_pretraining.tex',
    'one_ai_book_08_distributed.tex',
    'one_ai_book_09_post_training.tex',
    'one_ai_book_10_inference.tex',
);
# Many TikZ/pgfplots figures exceed pdfTeX's default main memory.
$pdflatex = 'pdflatex -cnf-line=main_memory=12000000 -cnf-line=extra_mem_top=6000000 -cnf-line=extra_mem_bot=6000000 -interaction=nonstopmode -halt-on-error %O %S';
$makeindex = 'makeindex %O -o %D %S';
