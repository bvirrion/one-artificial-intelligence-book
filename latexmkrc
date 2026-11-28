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
    'one_ai_book_11_evaluation.tex',
    'one_ai_book_12_generative_images.tex',
    'one_ai_book_13_generative_media.tex',
    'one_ai_book_14_vision_robotics_science.tex',
    'one_ai_book_15_production_ml.tex',
    'one_ai_book_16_agents.tex',
    'one_ai_book_17_alignment.tex',
    'one_ai_book_18_safeguards.tex',
    'one_ai_book_19_industry.tex',
    'one_ai_book_20_interviews_1.tex',
    'one_ai_book_07_hardware.tex',
    'one_ai_book_21_interviews_2.tex',
    'one_ai_book_22_interviews_3.tex',
);
# Many TikZ/pgfplots figures exceed pdfTeX's default main memory.
$pdflatex = 'pdflatex -cnf-line=main_memory=12000000 -cnf-line=extra_mem_top=6000000 -cnf-line=extra_mem_bot=6000000 -interaction=nonstopmode -halt-on-error %O %S';
$makeindex = 'makeindex %O -o %D %S';
