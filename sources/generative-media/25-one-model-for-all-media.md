# 25. One Model for All Media --- brief and source ledger

## Brief

- **Kind.** lesson, 15 pp
- **Hook.** A pipeline of our recogniser, our assistant and our synthesiser answers spoken questions about images with three models and loses the speaker's hesitation in the transcript; one backbone that reads image, audio and text tokens keeps it, and costs more to train than the three together.
- **Sections.** Pipelines of specialists; One backbone, many encoders; Tokens for everything; Mixing media in training; Interference and transfer; Choosing.
- **Defines.** cascaded pipeline; shared backbone; modality token; native multimodal model; modality interference.
- **Uses (defined elsewhere).** vision-language model, image token, projector (ch. 22); audio token, audio adapter (ch. 23); domain mixture (B6 ch. 6); mixture of experts (B5 ch. 18); negative transfer (B3 ch. 21); modality gap (B11 ch. 14); tail latency (B8); cost per token (B10 ch. 24).
- **Listing arc.** s01_cascade: ASR -> VLM -> TTS on spoken questions about scenes: accuracy and errors by stage; s02_error_compound: error of each stage and of the whole: the product rule and where it fails; s03_lost_info: questions whose answer depends on prosody (a question rise): the cascade loses it; s04_shared: one backbone with image and audio adapters and modality tokens, trained on all three; s05_mix: mixture weights of image, audio and text data: accuracy per medium; s06_interference: adding audio data lowers image accuracy at fixed size (or not): measured; s07_size: twice the backbone: interference shrinks?; s08_cost: training compute and inference latency, cascade against shared; s09_debug: a wrong answer: which stage of the cascade is at fault (inspectable), and in the shared model?; s10_decision: a decision table for a product (latency, accuracy, debuggability, data)
- **Staged failures.** wrong: the cascade's transcript drops prosody: the question rise is lost before the assistant sees it; wrong: more media in training at fixed size can lower each medium's accuracy (interference); wrong: per-stage accuracies that look fine multiply into a poor system
- **Figures.** schematic: cascade against shared backbone; chart: accuracy per medium against mixture weights; chart: interference against backbone size; chart: latency of a turn, cascade against shared
- **Lab components.** lab/alm.py only if ch. 23's audio slots must be shared (named at ch. 23); otherwise none new
- **Data.** Book 12's lab.scenes (generated coloured shapes with captions and layouts) and lab.scene_qa (questions, forms), seeded; no download; SPEECH; cached models of ch. 12-23
- **Weekend problem.** Pipeline or one model: from accuracy, cost and the interference curve to the named result, the backbone size at which the shared model matches the cascade on every medium on our tasks. Interview angles: when to build a cascade; what native multimodality buys; how mixtures interfere.
- **Facts to verify.** Reed et al. 2022, Gato (one network, many modalities): as stated; Aghajanyan et al. 2023, scaling laws for generative mixed-modal language models (interference and synergy): as stated; dated: public descriptions of natively multimodal models; not reproduced

## Ledger

| id | claim | source | URL | accessed | evidence | used in |
|---|---|---|---|---|---|---|
| F1 | S. Reed, K. Zolna, E. Parisotto, S. G. Colmenarejo, A. Novikov, G. Barth-Maron, M. Gimenez, Y. Sulsky, J. Kay, J. T. Springenberg, T. Eccles, J. Bruce, A. Razavi, A. Edwards, N. Heess, Y. Chen, R. Hadsell, O. Vinyals, M. Bordbar, N. de Freitas, "A Generalist Agent", arXiv:2205.06175, 2022 (TMLR 11/2022): "The same network with the same weights can play Atari, caption images, chat, stack blocks with a real robot arm"; it decides from context whether to output text, joint torques or button presses | paper | https://arxiv.org/abs/2205.06175 | 2026-11-15 | abstract (arXiv page) | sec:gii:one-model-for-all-media:tokens |
| F2 | A. Aghajanyan, L. Yu, A. Conneau, W.-N. Hsu, K. Hambardzumyan, S. Zhang, S. Roller, N. Goyal, O. Levy, L. Zettlemoyer, "Scaling Laws for Generative Mixed-Modal Language Models", arXiv:2301.03728, 2023: "over 250 experiments using seven different modalities and model sizes ranging from 8 million to 30 billion, trained on 5-100 billion tokens"; they "explicitly model the optimal synergy and competition due to data and model size as an additive term to previous uni-modal scaling laws" | paper | https://arxiv.org/abs/2301.03728 | 2026-11-15 | abstract (arXiv page) | sec:gii:one-model-for-all-media:interference |
