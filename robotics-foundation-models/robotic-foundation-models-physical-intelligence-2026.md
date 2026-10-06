# Robotic Foundation Models for Physical Intelligence

**Landscape, architectures, data, reinforcement learning, simulation, evaluation, and open/closed systems**

**Research date:** 2026-09-29

**Scope:** general-purpose robot learning, with emphasis on manipulation and humanoid/mobile-manipulator systems. Autonomous driving, pure navigation, and disembodied multimodal models are included only where they inform the robot-foundation-model stack.

---

## Executive summary

1. **There is no single object called a “robot foundation model.”** The term currently covers at least three distinct layers: (a) embodied reasoners that perceive and plan but call separate controllers, (b) vision-language-action (VLA) policies that emit motor commands, and (c) world models that predict physical futures for planning, training, or evaluation. Comparing these as if they were interchangeable is a category error.

2. **The dominant VLA architecture is becoming a two-speed system:** a pretrained vision-language backbone supplies semantics and task context, while a smaller action expert produces high-rate continuous action chunks. π0/π0.5, GR00T, CogACT, MolmoAct2, SmolVLA, and Figure Helix differ in details but share this broad pattern. Discrete autoregressive action tokens remain useful—especially with FAST-style tokenization—but continuous flow-matching or diffusion heads usually offer better temporal coherence and latency.

3. **Data diversity and the deployment data loop matter more than raw parameter count.** OpenVLA’s 7B model outperformed the much larger RT-2-X in its authors’ evaluation; compact systems such as Octo and SmolVLA can be competitive after adaptation. The strongest proprietary systems derive their advantage from private, high-quality, multi-robot deployment data, not simply from larger VLMs.

4. **Robot data is growing, but it is still tiny and fragmented relative to web data.** Open X-Embodiment unified roughly one million episodes across 22 robot embodiments; DROID added 76k in-the-wild trajectories; RoboMIND provides 107k multi-embodiment demonstrations; AgiBot World crossed one million trajectories on a standardized humanoid platform. Yet action spaces, camera layouts, calibration, embodiment, control rate, success labels, and licenses remain inconsistent.

5. **Imitation learning still supplies most useful behavior; RL is moving from specialist control into VLA post-training.** The frontier recipe is now: heterogeneous pretraining → supervised behavior cloning → task adaptation → deployment rollouts with successes, failures, interventions, and learned rewards → offline/online RL. Physical Intelligence’s RECAP/π*0.6, SimpleVLA-RL, VLA-RL, RoboReward, Robometer, and Skild’s self-play are representative.

6. **Simulation is essential but not sufficient.** GPU-parallel simulators are excellent for locomotion, low-level control, exploration, and generating failure data. For contact-rich manipulation, visual realism, deformables, friction, tolerances, and sensor/actuator dynamics still produce a large sim-to-real gap. The most credible pipelines mix simulation with real demonstrations and real deployment data rather than claiming simulation can replace them.

7. **Most leaderboards should be treated as local tests, not universal rankings.** LIBERO is nearly saturated; its results can be sensitive to preprocessing, termination rules, and normalization. A 2026 benchmark audit found shortcut solvability and weak statistical significance across popular suites. Real-world, double-blind, multi-site efforts such as RoboArena—and unified harnesses such as vla-eval—are healthier directions.

8. **Open models now cover the full experimentation stack.** LeRobot, Open X-Embodiment, OpenVLA/OFT, openpi, GR00T N1.7, MolmoAct2, SmolVLA, Octo, RDT, CogACT, X-VLA, RoboTwin, ManiSkill, Isaac Lab, and MuJoCo make serious research possible without a proprietary partner. Closed systems still lead in long-horizon deployment breadth, high-quality data flywheels, and integrated hardware reliability.

9. **The next bottleneck is not merely scaling.** The field needs embodiment-invariant representations, calibrated uncertainty, recovery behavior, tactile/force sensing, persistent memory, safe exploration, causal world models, and evaluation tied to useful work: throughput, intervention rate, damage risk, energy, and total cost—not only task success in fixed scenes.

---

## 1. What counts as a robotic foundation model?

A useful operational definition is:

> A pretrained model intended to transfer across multiple robot tasks, environments, objects, and preferably embodiments, and which can be adapted through prompting, fine-tuning, or post-training rather than trained from scratch for every deployment.

This definition excludes a narrow pick-and-place controller trained for one cell, even if it uses a large neural network. It includes four overlapping classes:

| Class | Input → output | Primary job | Representative systems |
|---|---|---|---|
| **Embodied reasoner / planner** | images/video, language, state → plans, code, skills, success judgments | semantic reasoning and long-horizon decomposition | PaLM-E, Gemini Robotics-ER 2 |
| **VLA policy** | images, language, proprioception → joint/EEF/base actions | closed-loop motor control | RT-2, OpenVLA, π0.5, GR00T N1.7, Gemini Robotics 2 |
| **World/action model** | state/video + candidate actions → future states/video/value | prediction, planning, synthetic data, evaluation | 1X World Model, Cosmos, LingBot-VA, VLA-JEPA |
| **Hierarchical robot brain** | multimodal context → goals → whole-body control | integrates slow reasoning with fast control | Figure Helix, Skild Brain/S1, Gemini Robotics 2 stack |

The boundaries are blurring. A modern VLA may predict depth or future video as an auxiliary objective; a reasoner may call a VLA as a tool; a world model may become the policy. The key design question is therefore not “VLA or not?” but **where semantics, physical prediction, and feedback control live, and at what rate each component operates**.

---

## 2. Architecture: the emerging design space

### 2.1 Canonical formulation

A VLA approximates a policy

\[
a_{t:t+H} \sim \pi_\theta(\;o_{t-k:t}^{vision},\;s_t^{proprio},\;\ell,\;c\;),
\]

where observations include one or more camera streams, robot state/proprioception, a language or demonstration prompt, and optional context such as embodiment identity or history. The output is usually a chunk of future actions over horizon \(H\), not a single instantaneous command.

The most consequential choices are the representation of actions, the temporal hierarchy, how the VLM and controller interact, and how heterogeneous embodiments are normalized.

### 2.2 Action representations

#### A. Discrete autoregressive action tokens

RT-1 discretized each action dimension into 256 bins and used a causal Transformer to predict actions. RT-2 recast actions as text-like tokens and co-fine-tuned web VQA and robot data, establishing the modern VLA idea. OpenVLA likewise predicts discretized actions with a pretrained VLM. This design is simple and reuses mature next-token infrastructure, but naïve per-dimension decoding is slow and can ignore the geometry of continuous control. [RT-1 architecture](https://research.google/blog/rt-1-robotics-transformer-for-real-world-control-at-scale/), [RT-2](https://deepmind.google/blog/rt-2-new-model-translates-vision-and-language-into-action/), [OpenVLA](https://openvla.github.io/)

FAST improves this family by tokenizing whole action trajectories more efficiently, making autoregressive action generation more competitive. Physical Intelligence’s openpi exposes both π0-FAST and flow-based π0/π0.5 checkpoints. [openpi](https://github.com/Physical-Intelligence/openpi)

**Strengths:** unified token interface, cross-entropy training, easy integration with LLM/VLM stacks.

**Weaknesses:** quantization error, sequential decoding latency, awkward multimodal continuous distributions.

#### B. Continuous regression and parallel action chunking

OpenVLA-OFT replaces slow token-by-token control with parallel decoding, continuous actions, action chunking, and an L1 objective; its authors report 25–50× faster inference and substantial gains over vanilla fine-tuning. [OpenVLA-OFT](https://openvla-oft.github.io/)

**Strengths:** simple, fast, strong after task-specific fine-tuning.

**Weaknesses:** unimodal regression can average incompatible behaviors and may be less expressive than generative heads.

#### C. Diffusion and flow-matching action experts

Diffusion Policy demonstrated that robot action sequences can be generated as conditional denoising trajectories under receding-horizon control. Octo, RDT-1B, CogACT, GR00T, π0/π0.5, SmolVLA, X-VLA, and MolmoAct2 extend this idea through diffusion Transformers or flow matching. [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/)

Typical design:

1. A vision-language backbone encodes images, instructions, and sometimes state.
2. A smaller action expert receives semantic/context features plus noisy action tokens.
3. The expert denoises or follows a learned flow to produce a continuous action chunk.
4. The robot executes only the first part and replans, often with action ensembling or real-time chunking.

This is currently the strongest general default for dexterous manipulation because it handles multimodal trajectories and temporally correlated actions. Its costs are iterative sampling, tuning the execution horizon, and avoiding discontinuities between chunks.

### 2.3 Monolithic versus componentized policies

| Pattern | Description | Advantages | Risks |
|---|---|---|---|
| **Monolithic token model** | one Transformer treats actions like language tokens | conceptually simple; shared representations | motor control competes with semantics; slow decoding |
| **VLM + action expert** | semantic backbone conditions a dedicated controller | separates cognition from high-rate action; continuous control | interface can become a bottleneck; joint training is delicate |
| **Dual-system hierarchy** | slow planner/reasoner generates latent goal/subtask; fast policy controls body | long horizons; whole-body control; easier recovery/planning | compounded errors; planner-controller mismatch |
| **World-model-guided policy** | predicts future observations/latents before or while acting | physical anticipation; planning and self-supervision | high compute; predictive fidelity does not guarantee control utility |

CogACT is a clean open example: DINOv2 + SigLIP vision, Llama-2 language, and a diffusion Transformer action module. Figure’s closed Helix uses a 7B VLM “System 2” to produce a semantic latent for a fast visuomotor “System 1.” GR00T N1.7 uses a Cosmos-Reason2/Qwen3-VL backbone with a flow-matching DiT head. [CogACT](https://cogact.github.io/), [Helix](https://www.figure.ai/news/helix), [GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T)

### 2.4 Time-scale separation is becoming unavoidable

Robots need decisions at radically different rates:

- **0.1–2 Hz:** task planning, dialogue, tool use, subtask selection.
- **1–10 Hz:** visual feedback and action-chunk replanning.
- **50–1,000+ Hz:** torque, impedance, balance, collision response.

A giant VLM cannot reliably close every control loop. Successful systems usually retain classical or learned low-level controllers beneath the VLA. “End-to-end” normally means pixels/language to target poses or joint commands, not raw motor currents without safety layers.

### 2.5 Cross-embodiment transfer

Cross-embodiment learning is difficult because two datasets can disagree in kinematics, coordinate frames, action dimensionality, control mode, camera count, and sampling rate. Common strategies include:

- padding all states/actions into a shared maximum-dimensional vector plus masks;
- converting actions to relative end-effector deltas;
- embodiment IDs or learned embodiment embeddings;
- per-dataset normalization statistics and adapters;
- soft prompts, as in X-VLA;
- modular action heads while sharing the perceptual-semantic trunk;
- latent actions learned from video, then grounded to each robot;
- retargeting human motion to robot kinematics.

GR00T N1.7 explicitly credits shared relative end-effector actions for transfer between human video and robots. X-VLA learns small soft prompts for each hardware/data domain and adapts new robots while freezing most of the backbone. [GR00T details](https://github.com/NVIDIA/Isaac-GR00T), [X-VLA](https://huggingface.co/docs/lerobot/xvla)

### 2.6 2D versus 3D perception

Most VLAs still consume RGB because web-pretrained VLMs are strongest there and RGB is universally available. But manipulation depends on metric geometry, contact, occlusion, and object permanence. Depth, point clouds, multi-view fusion, tactile sensing, force/torque, and explicit 3D tokens can improve precision and robustness. The tradeoff is hardware dependence: adding 3D often improves within-platform performance while making large-scale heterogeneous pretraining harder.

### 2.7 World models

World models play four increasingly important roles:

1. **Predictive representation learning:** predict future frames or latents as an auxiliary objective.
2. **Planning:** score candidate action sequences by predicted outcomes.
3. **Synthetic data:** generate visually diverse futures or translate simulation to realistic video.
4. **Evaluation/reward:** estimate task progress, success, or risk without executing every trial physically.

1X’s world model predicts future robot observations and task-level values; NVIDIA Cosmos supports video/world generation around the GR00T stack; LeRobot now integrates VLA-JEPA, LingBot-VA, FastWAM, and related policies. The near-term value is strongest in data generation, representation learning, and evaluation. Long-horizon model-predictive control remains limited by compounding visual and physical error. [1X World Model](https://www.1x.tech/discover/redwood-ai-world-model), [LeRobot model ecosystem](https://github.com/huggingface/lerobot)

---

## 3. Training recipes and the role of RL

### 3.1 The standard pipeline

Modern systems increasingly use a six-stage loop:

1. **Web/VLM pretraining:** language, images, video, spatial reasoning.
2. **Robot-policy pretraining:** heterogeneous teleoperation, scripted trajectories, sim data, and robot logs.
3. **Embodiment adaptation:** normalize state/action spaces and fine-tune to target hardware.
4. **Task post-training:** behavior cloning or parameter-efficient tuning on deployment tasks.
5. **Deployment collection:** autonomous rollouts, failures, interventions, corrections, preferences, and success labels.
6. **Policy improvement:** offline RL, online RL, reward-model-guided learning, DAgger-style corrections, or self-play.

The economic moat is stages 5–6. Public datasets make a strong base model possible; reliable deployment produces the exact failure data needed to improve it.

### 3.2 Why behavior cloning remains dominant

Supervised imitation is stable, scales with offline data, and avoids unsafe exploration. It works especially well when demonstrations densely cover the deployment distribution. Its core weakness is covariate shift: small mistakes lead to states absent from expert data, and the policy may not know how to recover.

Action chunking reduces compounding error and produces smooth motion, but long chunks can become stale when the scene changes. Receding-horizon execution, temporal ensembling, and asynchronous inference trade smoothness against responsiveness.

### 3.3 RL is re-entering the stack

RL is valuable when the system must exceed demonstrations, learn from failures, or optimize throughput and robustness rather than imitate teleoperator style. Recent directions:

- **Offline RL over mixed-quality robot data.** Learn from demonstrations, autonomous attempts, and interventions without constant on-robot exploration.
- **Outcome-reward RL in simulation.** SimpleVLA-RL applies scalable RL to OpenVLA-OFT and reports large gains on LIBERO and RoboTwin. [SimpleVLA-RL](https://proceedings.iclr.cc/paper_files/paper/2026/hash/cbfbcb4da14235bd69b134070898ae9d-Abstract-Conference.html)
- **Process/dense reward models.** VLA-RL segments trajectories and uses a VLM reward model; RoboReward and Robometer train general reward models from robot video, including negatives and partial progress. [VLA-RL](https://arxiv.org/abs/2505.18719), [RoboReward](https://arxiv.org/abs/2601.00675), [Robometer](https://robometer.github.io/)
- **Real-world advantage conditioning.** Physical Intelligence’s RECAP combines demonstrations, on-policy experience, and expert interventions; π*0.6 reportedly improves hard household/industrial tasks while reducing failures. [RECAP / π*0.6](https://www.physicalintelligence.company/download/pistar06.pdf)
- **Residual RL.** Keep a pretrained VLA frozen and learn a smaller residual controller, sometimes entirely in simulation, to correct object-centric errors. [Microsoft residual RL](https://www.microsoft.com/en-us/research/articles/object-centric-residual-rl/)
- **Self-play.** Particularly suitable for locomotion, sports, and adversarial/dynamic tasks where automatic rewards are available; Skild demonstrated this direction on simulated soccer. [Skild physical self-play](https://skild.ai/blogs/physical-self-play)

### 3.4 The hard parts of robot RL

1. **Reward specification:** sparse binary success is inefficient; VLM rewards can hallucinate or miss contact-level failures.
2. **Safety:** exploration can damage robots, objects, or people.
3. **Throughput:** real-time wall-clock interaction is far slower than token generation or game simulation.
4. **Non-stationarity:** camera calibration, wear, lighting, payload, and controller firmware drift.
5. **Reset cost:** many manipulation tasks need a human to restore the scene.
6. **Off-policy heterogeneity:** demonstrations, old policies, interventions, and current-policy rollouts have different distributions.
7. **Credit assignment:** a failure minutes later may originate in an early grasp or planning choice.

The likely winning recipe is not pure online RL. It is **human-in-the-loop, mostly-offline policy improvement with short bursts of safe on-policy collection**, automatic reset where possible, learned rewards audited by humans, and a hard safety controller beneath the learned policy.

---

## 4. Dataset landscape

### 4.1 Important public datasets

| Dataset | Approximate scale and coverage | Why it matters | Main caveats |
|---|---|---|---|
| **Open X-Embodiment (OXE)** | ~1M episodes aggregated across 22 robots, 21 institutions, 527 skills | canonical cross-embodiment corpus; RLDS standard; basis for RT-X, Octo, OpenVLA | highly heterogeneous quality, action spaces, cameras, and licensing; much data is simple tabletop manipulation |
| **DROID** | 76k trajectories / 350 h, 564 scenes, 86 tasks, distributed Franka setup | real scene diversity and reproducible hardware; strong for adaptation and real evaluation | one principal arm embodiment; large storage; calibration/version details matter |
| **BridgeData V2** | 60,096 trajectories across 24 environments on a low-cost WidowX setup | widely used real-robot manipulation corpus and evaluation platform | narrower embodiment and environment family |
| **RoboMIND** | 107k trajectories, 479 tasks, 4 embodiments, including grippers and dexterous hands | broader task vocabulary and embodiment mix; Apache-2.0 release | standardized collection improves consistency but may reduce wild-scene diversity |
| **AgiBot World** | >1M trajectories, 2,976 h, 217 tasks, 87 skills, 100+ robots/scenarios | scale, bimanual/humanoid focus, visuotactile/dexterous data | concentrated on one vendor’s platform; noncommercial/share-alike terms for parts of the release |
| **LeRobot community datasets** | thousands of hub datasets in a common Parquet + video format | low-cost hardware ecosystem, easy sharing and reproducible tooling | quality and annotations vary; many small datasets; duplicates and inconsistent tasks require curation |
| **RT-1 dataset** | 130k episodes, 700+ tasks, 13 Everyday Robots platforms over 17 months | seminal evidence that multitask robot data improves generalization | data/model ecosystem only partly open; tied to one mobile manipulator family |
| **RDT pretraining mix** | >1M episodes from 46 datasets | large open recipe for diffusion-based bimanual/general manipulation | dataset mixing and embodiment normalization are complex |
| **GR00T mixtures / EgoScale** | GR00T N1.7 reports diverse robot data plus 20k h of human egocentric video | shows human video can contribute transferable priors when action representation is aligned | full training mixture is not equivalently reproducible from public data alone |
| **AgiBot World 2026 RL release** | initial 11,430 trajectories across 14 tasks, including successful and failed autonomous rollouts and interventions | unusually valuable failure and correction data for RL | much smaller than demonstration-only corpora; early release |

Primary sources: [OXE](https://github.com/google-deepmind/open_x_embodiment), [DROID](https://droid-dataset.github.io/), [BridgeData V2](https://arxiv.org/abs/2308.12952), [RoboMIND](https://huggingface.co/datasets/x-humanoid-robomind/RoboMIND), [AgiBot World](https://agibot-world.com/blog/agibot_go1.pdf), [LeRobot](https://github.com/huggingface/lerobot), [RT-1](https://research.google/blog/rt-1-robotics-transformer-for-real-world-control-at-scale/), [RDT-1B](https://github.com/xuelianyuan/RDT-1B), [GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T), [AgiBot RL release](https://agibot.com/article/231/detail/95.html).

### 4.2 Dataset quality dimensions that matter

Episode count alone is misleading. A useful corpus should be characterized by:

- **task entropy:** how many meaningfully different behaviors, not language paraphrases;
- **scene/object diversity:** homes, factories, clutter, lighting, unseen instances;
- **state coverage:** successes, near misses, failures, recovery, and perturbations;
- **embodiment diversity:** arms, hands, mobile bases, humanoids, control modes;
- **precision:** calibration, timestamps, dropped frames, action/state alignment;
- **operator diversity:** different teleoperation styles and skill levels;
- **multimodality:** RGB, depth, proprioception, force/torque, tactile, audio;
- **temporal horizon:** atomic tasks versus multi-minute activities;
- **labels:** language, subtask boundaries, success/progress, safety events;
- **rights:** redistribution, commercial use, faces/voices, and derivative weights.

### 4.3 Data mixture strategy

A practical mixture resembles a pyramid:

1. **Internet text/image/video** for semantics and visual concepts.
2. **Egocentric human video** for object interactions and long-horizon task structure.
3. **Synthetic/simulation trajectories** for scale, failures, and rare states.
4. **Broad real-robot demonstrations** for grounded action priors.
5. **Target-robot data** for embodiment and calibration.
6. **Deployment experience** for robustness, recovery, and optimization.

Weighting should not simply follow raw sample count. Many teams use temperature-style reweighting, balanced task/robot sampling, quality filters, and per-domain normalization so that large repetitive datasets do not drown out rare but important behaviors.

---

## 5. Model landscape: open and closed

“Open” is not binary. At minimum distinguish: **paper**, **weights**, **inference code**, **fine-tuning code**, **pretraining code**, **training data**, and **commercially permissive license**.

### 5.1 Open or substantially reproducible systems

| System | Architecture / data | Openness | Research significance |
|---|---|---|---|
| **RT-1 / RT-1-X** | EfficientNet + TokenLearner + causal Transformer; discrete actions; RT-1-X trained cross-embodiment | RT-1 code and RT-1-X checkpoint/data tooling available | established scalable real-time robot Transformer and cross-robot transfer |
| **Octo (27M/93M)** | Transformer diffusion policy; 800k OXE episodes; language or goal-image conditioning | MIT code, weights, training recipe | compact, modular, easy adaptation baseline |
| **OpenVLA 7B** | Prismatic VLM (DINOv2 + SigLIP + Llama-2); discrete actions; 970k OXE episodes | weights, PyTorch training/fine-tuning code; underlying component licenses apply | canonical open VLA baseline |
| **OpenVLA-OFT** | OpenVLA with parallel continuous action chunks and L1 objective | code/models available | demonstrates that fine-tuning recipe and action head can matter more than base architecture |
| **CogACT** | Prismatic VLM + up-to-300M diffusion Transformer action head | code, weights, and stated MIT licensing | strong componentized cognition/action design |
| **RDT-1B** | diffusion Transformer; up to 3 views; 64-action horizon; >1M multi-robot episodes | MIT code, weights, and data recipe | major open bimanual diffusion foundation policy |
| **π0 / π0-FAST / π0.5** | PaliGemma-family VLM + flow action expert or FAST autoregressive tokenizer; >10k h robot data claimed | Apache-2.0 code and base/fine-tuned checkpoints; original full data mixture not public | strongest broadly used open adaptation stack; π0.5 adds open-world/high-level co-training |
| **SmolVLA 450M** | SmolVLM2 + ~100M flow action expert; <30k community episodes | open LeRobot code/weights and public compatible data | low compute and affordable hardware; strong accessibility |
| **GR00T N1.7** | Cosmos-Reason2/Qwen3-VL backbone + flow-matching DiT; robot/sim/human video | Apache-2.0, code, weights, fine-tuning and deployment stack | strongest open humanoid-oriented full stack; TensorRT/edge path |
| **X-VLA 0.9B** | flow-matching Transformer with embodiment/domain soft prompts; 290k episodes / 7 platforms | code/model integration through LeRobot | parameter-efficient cross-embodiment adaptation |
| **MolmoAct2** | Molmo2-ER backbone + state/action modeling + flow action expert; discrete pretraining then continuous post-training | weights, code, training/eval scripts, datasets and LeRobot integration | unusually complete open release with embodied reasoning and bimanual data |
| **LingBot-VLA 2.0** | cross-embodiment VLA with shared policy over multiple robot forms | code and weights released | large controlled cross-platform evaluation; useful but independent replication remains important |
| **Xiaomi-Robotics-1** | 5B-class VLA trained on >100k h claimed real manipulation trajectories | code/checkpoint released for post-training/deployment; training corpus not fully open | extreme data-scale claim and mobile-manipulation focus |

Primary sources: [RT-1](https://github.com/google-research/robotics_transformer), [Octo](https://github.com/octo-models/octo), [OpenVLA](https://github.com/openvla/openvla), [OFT](https://openvla-oft.github.io/), [CogACT](https://github.com/microsoft/CogACT), [RDT-1B](https://huggingface.co/robotics-diffusion-transformer/rdt-1b), [openpi](https://github.com/Physical-Intelligence/openpi), [SmolVLA](https://huggingface.co/blog/smolvla), [GR00T](https://github.com/NVIDIA/Isaac-GR00T), [X-VLA](https://huggingface.co/docs/lerobot/xvla), [MolmoAct2](https://github.com/allenai/molmoact2), [LingBot-VLA 2.0](https://github.com/Robbyant/lingbot-vla-v2), [Xiaomi-Robotics-1](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1).

### 5.2 Closed or access-limited systems

| System | Publicly described design/capability | Availability and caveat |
|---|---|---|
| **Gemini Robotics 2 / ER 2 / On-Device 2** | VLA for whole-body and dexterous control; separate embodied reasoner for planning/tool use; local variant | proprietary; VLA access through partners/trusted testers, ER via Google services. Strong evidence and model cards, but no weights/training corpus |
| **Figure Helix / Helix-02** | 7B VLM “S2” plus fast latent-conditioned visuomotor “S1”; full upper-body and multi-robot control | proprietary and tied to Figure hardware; vendor evaluations/demos |
| **Skild Brain / S1** | hierarchical omni-bodied system; S1 performs in-context learning from a single video and long-horizon tasks without weight updates | proprietary; claims rely primarily on internal benchmark suites and commercial deployments |
| **Physical Intelligence π*0.6** | RECAP advantage-conditioned VLA trained with demonstrations, autonomous experience, and interventions | paper/results public; newer RL checkpoint not released in openpi as of research date |
| **Covariant RFM-1** | commercial multimodal robotics foundation model for warehouse manipulation and language interaction | proprietary; product evidence, limited reproducible technical detail |
| **1X Redwood + 1X World Model** | home humanoid policy plus generative video/value model for predicting action consequences and evaluation | proprietary; technical world-model report but no public policy weights |
| **Tesla Optimus stack** | vision/multimodal foundation models, world modeling, large-scale data/auto-labeling, onboard control | highly closed; architecture and evaluation details are insufficient for scientific comparison |

Primary sources: [Gemini Robotics 2](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/), [Gemini model family](https://deepmind.google/models/gemini-robotics/), [Helix](https://www.figure.ai/news/helix), [Skild S1](https://skild.ai/blogs/s1), [π*0.6](https://www.physicalintelligence.company/download/pistar06.pdf), [Covariant](https://covariant.ai/), [1X World Model](https://www.1x.tech/discover/redwood-ai-world-model), [Tesla AI](https://www.tesla.com/en_au/AI).

### 5.3 What can actually be compared?

Not much across rows. Systems use different robots, sensors, action spaces, task distributions, reset rules, adaptation data, and success definitions. Parameter count is particularly weak as a predictor because:

- a frozen VLM may dominate the count while the learned action head is small;
- some models include language/world knowledge while others are pure policies;
- one model may be zero-shot and another heavily fine-tuned;
- one evaluation uses simulation while another uses selected real scenes;
- action frequency and latency can determine practical performance independently of nominal success.

---

## 6. Simulation, synthetic data, and sim-to-real

### 6.1 Major platforms

| Platform | Best use | Strengths | Limitations |
|---|---|---|---|
| **MuJoCo / MJX / MuJoCo Playground** | articulated control, locomotion, fast prototyping and sim-to-real | mature contact dynamics, permissive open source, lightweight, differentiable/JAX ecosystem | less turnkey photorealistic scene generation than Omniverse-style stacks |
| **NVIDIA Isaac Sim + Isaac Lab** | large-scale GPU RL/IL, humanoids, synthetic sensors, digital twins | PhysX/RTX/OpenUSD, parallel training, domain randomization, GR00T integration | heavy NVIDIA dependency; asset/physics tuning still substantial |
| **ManiSkill / SAPIEN** | manipulation benchmarks and fast visual simulation | GPU parallelism, many tasks/objects, demonstrations, tuned RL/IL baselines | benchmark physics and scene assumptions may not match deployment |
| **RoboSuite / LIBERO** | standardized tabletop manipulation and lifelong/multitask policy research | easy comparison and large research ecosystem | fixed scenes and shortcut risks; LIBERO is saturated |
| **RoboTwin 2.0** | bimanual manipulation and domain-randomized data generation | 50+ tasks, generative digital twins, embodiment adaptation | still simulation; reported scores depend on task/version/protocol |
| **BEHAVIOR-1K / OmniGibson** | long-horizon household activity and mobile manipulation | 1,000 human-grounded activities, rich object-state semantics | complex, expensive, difficult for current policies; sim-real gap |
| **RLBench** | broad language-conditioned manipulation tasks | established task suite and demonstration generation | CoppeliaSim-specific assumptions and older rendering/control stack |
| **Meta-World** | multi-task and meta-RL | fast and standardized 50-task suite | simple tabletop state distribution; weak proxy for open-world robotics |

Sources: [MuJoCo](https://github.com/google-deepmind/mujoco), [Isaac Lab](https://developer.nvidia.com/isaac/lab), [ManiSkill](https://www.maniskill.ai/), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [RoboTwin 2.0](https://robotwin-platform.github.io/doc/), [BEHAVIOR-1K](https://behavior.stanford.edu/).

### 6.2 Where simulation works well

- balance, locomotion, recovery, and whole-body control;
- large-scale RL with dense rewards;
- rare failures, unsafe states, and adversarial perturbations;
- camera/lighting/background randomization;
- generating kinematically valid trajectory variations from demonstrations;
- testing software integration and basic policy compatibility;
- controlled ablations and reproducible comparisons.

### 6.3 Where it remains weak

- deformables, liquids, transparent/reflective objects;
- contact-rich insertion and tight tolerances;
- tactile and force realism;
- cable routing, cloth topology, and tool wear;
- latency, backlash, compliance, calibration drift, and hardware faults;
- human behavior and clutter distributions;
- photorealism that also preserves physically correct geometry.

### 6.4 Effective sim-to-real methods

1. domain randomization over visuals, dynamics, delays, camera calibration, and actuation;
2. system identification and learned actuator models;
3. real-to-sim reconstruction of deployment scenes;
4. sim-and-real co-training rather than sequential transfer only;
5. residual policies trained in sim around a real-trained base VLA;
6. privileged-state teachers distilled into vision policies;
7. world-model or video translation to narrow the visual gap;
8. rapid real-world fine-tuning and intervention collection after transfer.

NVIDIA reports that synthetic trajectories combined with real data improved GR00T N1 over real-only training in its internal evaluation, but this should be read as evidence for a mixed-data recipe, not as a universal percentage transferable to other robots. [GR00T synthetic pipeline](https://developer.nvidia.com/blog/building-a-synthetic-motion-generation-pipeline-for-humanoid-robot-learning)

---

## 7. Evaluation and leaderboards

### 7.1 What should be measured?

A credible evaluation matrix spans:

| Axis | Example metrics |
|---|---|
| **Task competence** | success rate, progress, completion time, throughput |
| **Generalization** | unseen object, scene, instruction, task, embodiment, morphology |
| **Robustness** | lighting, distractors, camera shifts, clutter, perturbations, wear |
| **Long horizon** | consecutive subtask success, average chain length, recovery rate |
| **Dexterity** | insertion tolerance, grasp stability, slip, in-hand manipulation |
| **Interactivity** | interruption, redirection, language correction, human collaboration |
| **Safety** | collisions, force limits, unsafe-command refusal, near misses |
| **Efficiency** | control frequency, latency, GPU power, data and fine-tuning cost |
| **Reliability** | mean time between interventions, reset burden, variance across days/sites |
| **Uncertainty** | calibrated failure prediction, abstention, help-seeking quality |

### 7.2 Benchmark map

| Benchmark | Primary signal | Metric / protocol | Best interpretation |
|---|---|---|---|
| **LIBERO** | tabletop multitask/lifelong transfer | average success over Spatial, Object, Goal, Long/100 suites | useful training/eval sanity check; increasingly saturated |
| **CALVIN** | long-horizon language-conditioned manipulation | average successful length in 5-task sequences | temporal composition in a constrained simulated world |
| **SimplerEnv** | real-to-sim reproduction of Google/WidowX setups | task success under matched scenes | rough proxy for real policies, sensitive to sim and preprocessing |
| **RoboTwin 2.0** | bimanual manipulation under domain randomization | easy/hard or clean/randomized success | cross-domain bimanual robustness in simulation |
| **RoboCasa** | kitchen and household manipulation | task success / progress across generated scenes | more realistic scene and task diversity than simple tabletop suites |
| **VLABench** | world knowledge, implicit instructions, long horizon | success and progress; VLM planning evaluation | semantic and planning stress test |
| **BEHAVIOR-1K** | everyday mobile/whole-body household activities | activity progress, success, efficiency | aspirational long-horizon household benchmark |
| **RoboArena** | distributed, real-world DROID-platform policy comparison | double-blind A/B comparisons and ranking | one of the most credible generalist real-robot directions |
| **RoboDojo** | unified sim-and-real generalist evaluation | success, generalization, precision, long horizon, memory | broader 2026 effort with independent leaderboard stewardship |

Sources: [LIBERO](https://libero-project.github.io/main.html), [CALVIN](https://github.com/mees/calvin), [ManiSkill/Simpler-related ecosystem](https://maniskill.readthedocs.io/en/latest/), [RoboTwin](https://robotwin-platform.github.io/doc/), [VLABench](https://vlabench.github.io/), [BEHAVIOR](https://behavior.stanford.edu/), [RoboArena](https://robo-arena.github.io/), [RoboDojo](https://robodojo-benchmark.com/).

### 7.3 Current leaderboard resources

- [Ai2 VLA evaluation harness leaderboard](https://allenai.github.io/vla-evaluation-harness/leaderboard/) — unified harness across many simulation environments; preferable when comparing models under one stack.
- [RoboArena](https://robo-arena.github.io/) — real-world, distributed, double-blind comparisons.
- [RoboDojo](https://robodojo-benchmark.com/) — sim-and-real evaluation with multiple capability axes.
- [VLA Leaderboard](https://vlaleaderboard.com/) — broad community aggregator; useful index, but numbers originate from heterogeneous papers/protocols and should not be treated as one global ranking.
- [AgiBot World Challenge](https://agibot-world.com/challenge2025) — standardized challenge and evaluation server around AgiBot tasks.
- [SafeVLA-Bench](https://safevla.org/) — emerging focus on safety-performance tradeoffs.

**Selected reported leaders on 2026-09-29:** the community [VLA Leaderboard](https://vlaleaderboard.com/) listed SimpleVLA-RL/OpenVLA-OFT at 99.1% average success on LIBERO, Flower at 4.53 average chain length on CALVIN, ImageWAM at 93.2% on RoboTwin “Easy,” x-VLA at 51.0% average success on VLABench, and GR00T N1.6 at 26.3% average progress on BEHAVIOR. These are useful signposts, **not a transitive global ranking**: they come from different papers, codebases, task versions, adaptation budgets, and evaluation protocols. Near-ceiling LIBERO scores in particular should not be read as solved real-world manipulation.

### 7.4 Why rankings are fragile

The 2026 audit *What Are We Actually Benchmarking in Robot Manipulation?* identifies shortcut solvability, weak statistical significance, benchmark overfitting, and data-source dependence. It reports that a small probe without language can approach state of the art on LIBERO and that modest pose changes can sharply degrade CALVIN policies. [Benchmark audit](https://arxiv.org/abs/2606.04233)

The vla-eval reproducibility study found that hidden or undocumented preprocessing, normalization, and termination semantics can materially alter results even when headline numbers are otherwise reproducible. [vla-eval](https://arxiv.org/abs/2603.13966)

Therefore every serious result should report:

- exact code/commit, simulator version, assets, seeds, and normalization stats;
- zero-shot versus fine-tuned status and all adaptation data;
- number of trials and confidence intervals;
- task-level results, not only macro averages;
- preprocessing, camera crops, control rate, action/execution horizon;
- failure taxonomy and videos of randomly selected rollouts;
- real-world replication across days, operators, and at least two sites when feasible.

---

## 8. Key research tensions

### 8.1 Scale versus embodiment grounding

Web-pretrained VLMs provide semantic priors, but they do not know a robot’s backlash, reachability, grasp friction, or camera calibration. Physical capability still comes from grounded trajectories. The practical pattern is to preserve broad semantics while attaching or fine-tuning a physically grounded action system.

### 8.2 Generality versus reliability

A generalist model covers more tasks but may be less reliable on each one than a specialist. Commercial systems often use a generalist backbone plus task-specific post-training, guards, and recovery logic. “One model” in a demo rarely means no task configuration or safety stack.

### 8.3 End-to-end learning versus modularity

End-to-end policies reduce brittle hand-designed interfaces and can exploit raw data. Modular stacks remain easier to debug, certify, constrain, and repair. The emerging compromise is learned modules connected by rich latent or structured interfaces, with hard real-time safety below them.

### 8.4 Language versus demonstration prompts

Language is excellent for semantic goals but underspecifies geometry, timing, style, and contact. Video demonstrations are information-rich but harder to align across viewpoints and embodiments. Skild S1 and related work suggest demonstration prompting may become the physical equivalent of in-context learning, especially for long-horizon or nuanced tasks. [Skild S1](https://skild.ai/blogs/s1)

### 8.5 Real data versus simulation versus human video

- Real robot data gives correct embodiment/action grounding but scales slowly.
- Simulation gives abundant actions and failures but imperfect physics/appearance.
- Human video gives task and interaction diversity but lacks robot actions.

The winning strategy is triangular: use human video for semantic/behavioral priors, simulation for coverage and exploration, and real robot data for grounding and validation.

### 8.6 Foundation model versus data engine

The durable product is usually the **data-and-evaluation flywheel**, not a frozen checkpoint. A deployment that records failures, solicits interventions, labels success, retrains safely, and detects regression can outpace a nominally stronger base model without that loop.

---

## 9. Safety and deployment readiness

Physical agents add hazards absent from chat systems. Safety should be layered:

1. **Semantic safety:** reject dangerous goals and recognize people, fragile objects, and restricted zones.
2. **Planning safety:** check feasibility, collision, load, and tool constraints before execution.
3. **Control safety:** torque/velocity/workspace limits, collision detection, impedance control, and emergency stops.
4. **Runtime monitoring:** out-of-distribution detection, uncertainty, watchdogs, and automatic pause/help requests.
5. **Operational safety:** geofencing, permissions, maintenance, logs, incident review, and staged rollout.

Google describes a similar semantic/physical/operational layered framework for Gemini Robotics. [Gemini Robotics safety](https://deepmind.google/models/gemini-robotics/responsibly-advancing-ai-and-robotics/)

Minimum deployment evidence should include intervention rate, collision/force statistics, unsafe-command behavior, recovery after perturbation, latency tails, hardware fault handling, and regression testing—not just selected successful videos.

---

## 10. Practical recommendations for a research program

### 10.1 If the goal is scientific comparison

1. Start with **OpenVLA-OFT, π0.5/openpi, GR00T N1.7, MolmoAct2, and SmolVLA** as representative open baselines across model sizes and action heads.
2. Use a common data adapter (preferably LeRobot) and preserve original raw timestamps/calibration.
3. Evaluate on at least two simulation suites with different engines plus a real platform.
4. Include a strong non-foundation baseline such as ACT or Diffusion Policy trained from scratch on the target data.
5. Separate zero-shot, few-shot, and full fine-tuning results.
6. Report data-efficiency curves, not one adaptation budget.
7. Test perturbations and recovery, not only nominal initial states.
8. Publish randomly sampled rollouts and uncertainty intervals.

### 10.2 If the goal is a real product

Prioritize in this order:

1. task value and measurable throughput;
2. hardware reliability and reset automation;
3. data collection and annotation loop;
4. safety controller and monitoring;
5. a strong adaptable policy baseline;
6. evaluation in the actual deployment distribution;
7. only then, broader foundation-model scaling.

For many products, a compact policy with excellent target data and recovery logic will beat a frontier generalist model with weak integration.

### 10.3 Recommended experimental stack

- **Data/runtime:** LeRobot format and policy API.
- **Base policies:** SmolVLA for cheap iteration; π0.5/OpenVLA-OFT for general manipulation; GR00T N1.7 for humanoid/bimanual work; MolmoAct2 for open embodied-reasoning experiments.
- **Simulation:** ManiSkill for fast manipulation, Isaac Lab for humanoid/large-scale GPU training, MuJoCo for clean control and sim-to-real work.
- **Evaluation:** vla-eval plus task-specific real-world trials; RoboArena-compatible DROID setup if feasible.
- **RL:** first collect autonomous failures/interventions; train a success/progress model; begin with offline or residual RL before unrestricted online exploration.
- **Observability:** store images, state, action, inference latency, controller flags, intervention reason, outcome, and software/model versions for every rollout.

---

## 11. Open research questions

1. **Embodiment tokenization:** can one representation preserve kinematics, dynamics, and morphology without hand-built adapters?
2. **Action semantics:** what is the equivalent of a good tokenizer for continuous, contact-rich trajectories?
3. **Persistent physical memory:** how should a robot remember object locations, failed attempts, tool state, and household preferences over days?
4. **World-model utility:** which predictive objectives actually improve closed-loop control rather than only video quality?
5. **Tactile-scale pretraining:** how can touch/force data be standardized and scaled across hands and grippers?
6. **Safe exploration:** can uncertainty-aware policies choose informative actions while bounding physical risk?
7. **Reward reliability:** how can learned reward models distinguish genuine completion from visual shortcuts and adversarial states?
8. **Long-horizon credit:** how should policies learn that a late failure was caused by an early setup mistake?
9. **Recovery as a first-class task:** can datasets and benchmarks explicitly reward diagnosis, undoing, and asking for help?
10. **Honest scaling laws:** do capability gains follow model size, data hours, task entropy, robot diversity, or deployment feedback—and where do they saturate?
11. **Evaluation economics:** can real-world benchmarks scale without sacrificing blindness, reproducibility, and hardware consistency?
12. **Certification:** how can adaptive models be validated when weights, data, and environment continue to change?

---

## 12. Bottom line

Robotic foundation models have moved beyond “LLM as planner” demos into practical pretrained policies that can be adapted across tasks and hardware. The strongest architectural convergence is **a semantic VLM plus a continuous action expert, deployed inside a hierarchical control stack**. The strongest training convergence is **heterogeneous pretraining followed by deployment-driven correction and RL**. The strongest infrastructure convergence is **LeRobot-style data/runtime standardization plus GPU simulation and real-world evaluation**.

But the field is not at an ImageNet or Chatbot Arena moment yet. Robot results remain deeply entangled with hardware, data collection, preprocessing, task setup, and human resets. Simulation benchmark saturation is advancing faster than robust real-world autonomy. Consequently, the most meaningful measure of progress is not a single leaderboard score. It is **how quickly a system can acquire a new useful task, how reliably it performs across real variation, how safely it fails and recovers, and how much human labor is required per hour of autonomous work**.

---

## Curated reading list

### Foundations

- [RT-1: Robotics Transformer for Real-World Control at Scale](https://arxiv.org/abs/2212.06817)
- [PaLM-E: An Embodied Multimodal Language Model](https://arxiv.org/abs/2303.03378)
- [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](https://arxiv.org/abs/2307.15818)
- [Open X-Embodiment and RT-X](https://arxiv.org/abs/2310.08864)
- [Diffusion Policy](https://arxiv.org/abs/2303.04137)

### Open generalist policies

- [Octo](https://arxiv.org/abs/2405.12213)
- [OpenVLA](https://arxiv.org/abs/2406.09246)
- [RDT-1B](https://arxiv.org/abs/2410.07864)
- [π0](https://arxiv.org/abs/2410.24164)
- [CogACT](https://arxiv.org/abs/2411.19650)
- [SmolVLA](https://arxiv.org/abs/2506.01844)
- [π0.5](https://www.physicalintelligence.company/download/pi05.pdf)
- [MolmoAct2](https://arxiv.org/abs/2605.02881)
- [Xiaomi-Robotics-1](https://arxiv.org/abs/2607.15330)

### RL and self-improvement

- [VLA-RL](https://arxiv.org/abs/2505.18719)
- [SimpleVLA-RL](https://arxiv.org/abs/2509.09674)
- [π*0.6 / RECAP](https://www.physicalintelligence.company/download/pistar06.pdf)
- [RoboReward](https://arxiv.org/abs/2601.00675)
- [Robometer](https://robometer.github.io/)

### Evaluation

- [RoboArena](https://arxiv.org/abs/2506.18123)
- [vla-eval](https://arxiv.org/abs/2603.13966)
- [What Are We Actually Benchmarking in Robot Manipulation?](https://arxiv.org/abs/2606.04233)
- [RoboDojo](https://robodojo-benchmark.com/)

### Living code and ecosystem references

- [LeRobot](https://github.com/huggingface/lerobot)
- [openpi](https://github.com/Physical-Intelligence/openpi)
- [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T)
- [Ai2 MolmoAct2](https://github.com/allenai/molmoact2)
- [VLA evaluation harness](https://github.com/allenai/vla-evaluation-harness)

---

## Research notes and confidence

- The report prioritizes original papers, official lab/model pages, repositories, model cards, and benchmark sites.
- Vendor-reported real-world capabilities are labeled as such and are not assumed to be independently reproduced.
- Model and leaderboard status changes quickly; the tables are a snapshot as of 2026-09-29.
- “Open source” is used cautiously. A public repository may still depend on restricted base-model licenses or unreleased pretraining data; artifact-level openness is more informative than a binary label.
