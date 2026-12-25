interface Link {
  label: string;
  url: string;
}

interface ResearchInterest {
  code: string;
  title: string;
  description: string;
}

interface Profile {
  name: string;
  intro: string;
  researchInterests: ResearchInterest[];
  links: Link[];
}

interface NewsItem {
  date: string;
  body: string;
}

interface Publication {
  title: string;
  authors: string;
  venue: string;
  venueShort: string;
  year: string;
  featured?: boolean;
  links?: Link[];
  pending?: string[];
}

export const scholarUrl = 'https://scholar.google.com/citations?user=QnBzRsIAAAAJ&hl=en';

export const profileData: Profile = {
  name: 'Duo Zhou',
  intro: `I am a Computer Science Ph.D. student at the <a href="https://illinois.edu/" target="_blank" rel="noopener">University of Illinois Urbana-Champaign</a>. I study how to make increasingly capable AI systems reliable - from the optimization and post-training methods that shape model behavior to the agents and multi-agent systems that act, coordinate, and improve over time. My work develops scalable algorithms, formal guarantees, and system-level mechanisms for reinforcement learning, neural network verification, and recursive self-improvement.`,
  researchInterests: [
    {
      code: '01',
      title: 'Trustworthy Agentic AI',
      description: `I study reliable agents and multi-agent systems that can plan, coordinate, and improve over long horizons. My current focus includes recursive self-improvement (RSI), agent governance, verifiable execution, and the system foundations needed to keep increasingly capable agents aligned and auditable.`,
    },
    {
      code: '02',
      title: 'Optimization, Post-Training & Verification',
      description: `I develop optimization methods and theory for model post-training, reinforcement learning, and neural network verification. The goal is to connect principled objectives and formal guarantees with scalable algorithms that work on real systems.`,
    },
  ],
  links: [
    { label: 'Email', url: 'mailto:duozhou2@illinois.edu' },
    { label: 'Scholar', url: scholarUrl },
    { label: 'GitHub', url: 'https://github.com/Lemutisme' },
  ],
};

export const newsData: NewsItem[] = [
  { date: 'Nov. 2026', body: 'New research note on <strong><a href="/blog/reward-scaling-normalization/">Your Reward Shaping Might Disappear at Normalization</a></strong>: GRPO within-group standardization cancels a positive per-prompt reward scale (KAPPO, Matrenok et al.) unless that scale is applied after normalization, with a companion reading of gradient interference in group-aware RLHF. <a href="/blog/reward-scaling-normalization/">Read the research note</a>.' },
  { date: 'Nov. 2026', body: 'New research note on <strong><a href="/projects/geometric-unlearning/">Geometric-Disentanglement Unlearning</a></strong> (<strong>EMNLP 2026 Main</strong>): why Euclidean orthogonality is not retain invariance under adaptive optimizers, and how projecting in the optimizer\'s metric separates forgetting from capability preservation. <a href="/blog/geometric-unlearning/">Read the research note</a>.' },
  { date: 'Nov. 2026', body: 'New research note on <strong><a href="/projects/distributionally-robust-control/">DR-SAC</a></strong> (<strong>ICLR 2026</strong>): making worst-case soft Bellman backups tractable in offline continuous control via KL duality and functional optimization. <a href="/blog/dr-sac/">Read the research note</a>.' },
  { date: 'Nov. 2026', body: '<strong><a href="/cumulative-fisher/">Cumulative Fisher Protection</a></strong> corrects accumulated parameter drift after each optimizer step and can recover instruction following in one pass over a trained checkpoint. <a href="/cumulative-fisher/paper.pdf?v=4">Paper</a> · <a href="https://github.com/Yuming-Lu/cumulative-fisher-protection">Code</a>. <strong><a href="/projects/procontract/">ProContract</a></strong> keeps a long-horizon agent\'s responsibilities outside the harness. Both under review.' },
  { date: 'Nov. 2026', body: '<strong><a href="/projects/gradient-interference-rlhf/">Gradient Interference in Group-Aware RLHF</a></strong>: single-reward RLHF can collapse for a minority group while the group rewards stay positively correlated. arXiv and code coming soon. <a href="/blog/reward-scaling-normalization/">Read the research note</a>.' },
  { date: 'Oct. 2026', body: '<strong><a href="/projects/gear/">GEAR</a></strong>, our GPU-accelerated global solver for bounded continuous nonlinear programs via linear bound propagation, accepted to <strong>NeurIPS 2026</strong>. <a href="https://arxiv.org/abs/2611.10487">arXiv</a> · <a href="/blog/gear/">Read the research note</a>.' },
  { date: 'Aug. 2026', body: '<strong><a href="/projects/geometric-unlearning/">Geometric-Disentanglement Language Model Unlearning</a></strong> accepted to EMNLP 2026 Main. <a href="/blog/geometric-unlearning/">Read the research note</a>.' },
  { date: 'Jul. 2026', body: 'Won VNN-COMP 2026 on CAV 2026.' },
  { date: 'May 2026', body: '<strong>InvSTG-PLM</strong> accepted to KDD 2026.' },
  { date: 'Apr. 2026', body: '<strong>Lookahead Branching</strong> accepted to IJCAI 2026.' },
  { date: 'Mar. 2026', body: '<strong>AdaFuse</strong> accepted to ACL 2026 Main.' },
  { date: 'Jan. 2026', body: '<strong><a href="/projects/distributionally-robust-control/">DR-SAC</a></strong> accepted to ICLR 2026. <a href="/blog/dr-sac/">Read the research note</a>.' },
  { date: 'Nov. 2025', body: '<strong>ShortageSim</strong> accepted to AAAI 2026 as an oral presentation.' },
  { date: 'Sep. 2025', body: '<strong>Clip-and-Verify</strong> accepted to NeurIPS 2025.' },
  { date: 'Jul. 2025', body: 'Won VNN-COMP 2025 on CAV 2025.' },
  { date: 'Sep. 2024', body: '<strong>BICCOS</strong> accepted to NeurIPS 2024.' },
];

export const publicationsData: Publication[] = [
  {
    title: 'Not All Reward Heterogeneity is Value Conflict: Gradient Interference in Group-Aware RLHF',
    authors: 'Mingxuan Cui, Yuji Zhang, <strong>Duo Zhou</strong>',
    venue: 'Manuscript',
    venueShort: 'MANUSCRIPT',
    year: '2026',
    pending: ['arXiv coming soon', 'Code coming soon'],
    links: [
      { label: 'Project', url: '/projects/gradient-interference-rlhf/' },
    ],
  },
  {
    title: 'Where the Policy Moves Matters: Capability Preservation via Cumulative Fisher Protection in Post-Training',
    authors: 'Yuming Lu, <strong>Duo Zhou<sup>†</sup></strong> (project lead), Lanran Fang, Grani A. Hanasusanto',
    venue: 'Under review',
    venueShort: 'UNDER REVIEW',
    year: '2026',
    links: [
      { label: 'Paper', url: '/cumulative-fisher/paper.pdf?v=4' },
      { label: 'Project', url: '/cumulative-fisher/' },
      { label: 'Code', url: 'https://github.com/Yuming-Lu/cumulative-fisher-protection' },
    ],
  },
  {
    title: 'ProContract: Decoupling Responsibility and Progress from the Harness in Long-Horizon Agents',
    authors: '<strong>Duo Zhou</strong>, Ruizhong Qiu, Yuji Zhang, Hanghang Tong, Eddie Zhang, Jerry Bai',
    venue: 'Under review',
    venueShort: 'UNDER REVIEW',
    year: '2027',
    pending: ['arXiv coming soon', 'Code coming soon'],
    links: [
      { label: 'Project', url: '/projects/procontract/' },
      { label: 'Prototype', url: 'https://github.com/Lemutisme/opencode/tree/capability-rsi' },
    ],
  },
  {
    title: 'GEAR: A GPU-Accelerated Global Solver for Bounded Continuous Nonlinear Programs via Linear Bound Propagation',
    authors: '<strong>Duo Zhou</strong>, Hesun Chen, Xiangru Zhong, Grani A. Hanasusanto, Huan Zhang',
    venue: 'Advances in Neural Information Processing Systems · NeurIPS 2026',
    venueShort: "NeurIPS '26",
    year: '2026',
    links: [
      { label: 'arXiv', url: 'https://arxiv.org/abs/2611.10487' },
      { label: 'PDF', url: 'https://arxiv.org/pdf/2611.10487' },
      { label: 'OpenReview', url: 'https://openreview.net/forum?id=3WdBmyLLLC' },
      { label: 'Project', url: '/projects/gear/' },
      { label: 'Blog', url: '/blog/gear/' },
    ],
  },
  {
    title: 'Geometric-Disentanglement Language Model Unlearning',
    authors: '<strong>Duo Zhou*</strong>, Yuji Zhang*, Tianxin Wei, Ruizhong Qiu, Ke Yang, Xiao Lin, Cheng Qian, Jingrui He, Hanghang Tong, Heng Ji, Huan Zhang',
    venue: 'Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing · Main Conference',
    venueShort: "EMNLP '26",
    year: '2026',
    links: [
      { label: 'arXiv', url: 'https://arxiv.org/abs/2511.17100' },
      { label: 'Code', url: 'https://github.com/Lemutisme/Geometric-Unlearning' },
      { label: 'Project', url: '/projects/geometric-unlearning/' },
      { label: 'Blog', url: '/blog/geometric-unlearning/' },
    ],
  },
  {
    title: 'Invariant Structure Learning with Pre-trained Language Models for Spatio-temporal Graph',
    authors: 'Ting Wang*, <strong>Duo Zhou*</strong>, Daqian Shi, Hao Tang, Hao Deng, Shengjie Zhao',
    venue: 'Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pp. 5045-5056',
    venueShort: "KDD '26",
    year: '2026',
    links: [
      { label: 'Paper', url: 'https://doi.org/10.1145/3770855.3818006' },
      { label: 'Code', url: 'https://github.com/tingwang25/InvSTG-PLM' },
    ],
  },
  {
    title: 'AdaFuse: Adaptive Ensemble Decoding for Large Language Models',
    authors: 'Chengming Cui*, Tianxin Wei*, Ziyi Chen, Ruizhong Qiu, Zhichen Zeng, Zhining Liu, Xuying Ning, <strong>Duo Zhou</strong>, Jingrui He',
    venue: 'Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics · Main Conference, pp. 42644-42657',
    venueShort: "ACL '26",
    year: '2026',
    links: [
      { label: 'Paper', url: 'https://aclanthology.org/2026.acl-long.1974/' },
      { label: 'Code', url: 'https://github.com/CCM0111/AdaFuse' },
    ],
  },
  {
    title: 'Lookahead Branching for Neural Network Verification',
    authors: 'Liam Davis, <strong>Duo Zhou</strong>, Huan Zhang, Guy Katz, Clark W. Barrett, Haoze Wu',
    venue: 'Proceedings of the 35th International Joint Conference on Artificial Intelligence',
    venueShort: "IJCAI '26",
    year: '2026',
    links: [
      { label: 'Paper', url: 'https://openreview.net/forum?id=lX9Eto4L1O' },
      { label: 'Project', url: '/projects/neural-network-verification/' },
    ],
  },
  {
    title: 'DR-SAC: Distributionally Robust Soft Actor-Critic for Reinforcement Learning under Uncertainty',
    authors: 'Mingxuan Cui*, <strong>Duo Zhou*<sup>†</sup></strong>, Yuxuan Han, Grani A. Hanasusanto, Qiong Wang, Huan Zhang, Zhengyuan Zhou',
    venue: 'The Fourteenth International Conference on Learning Representations Vol. 2026, pp. 92720-92750',
    venueShort: "ICLR '26",
    year: '2026',
    links: [
      { label: 'Paper', url: 'https://openreview.net/forum?id=a19MA0ksbc' },
      { label: 'Code', url: 'https://github.com/Lemutisme/DR-SAC' },
      { label: 'Project', url: '/projects/distributionally-robust-control/' },
      { label: 'Blog', url: '/blog/dr-sac/' },
    ],
  },
  {
    title: 'E-Globe: Scalable ε-Global Verification of Neural Networks via Tight Upper Bounds and Pattern-Aware Branching',
    authors: 'Wenting Li, Saif R. Kazi, Russell Bent, <strong>Duo Zhou</strong>, Huan Zhang',
    venue: 'arXiv preprint arXiv:2602.05068',
    venueShort: 'PREPRINT',
    year: '2026',
    links: [
      { label: 'arXiv', url: 'https://arxiv.org/abs/2602.05068' },
    ],
  },
  {
    title: 'Agentic Reasoning for Large Language Models',
    authors: 'Tianxin Wei, Ting-Wei Li, Zhining Liu, Xuying Ning, Ze Yang, Jiaru Zou, Zhichen Zeng, Ruizhong Qiu, Xiao Lin, Dongqi Fu, Zihao Li, Mengting Ai, <strong>Duo Zhou</strong>, Wenxuan Bao, Yunzhe Li, Gaotang Li, Cheng Qian, Yu Wang, Xiangru Tang, Yin Xiao, Liri Fang, Hui Liu, Xianfeng Tang, Yuji Zhang, Chi Wang, Jiaxuan You, Heng Ji, Hanghang Tong, Jingrui He',
    venue: 'Transactions on Machine Learning Research',
    venueShort: "TMLR '26",
    year: '2026',
    links: [
      { label: 'Paper', url: 'https://openreview.net/forum?id=2HIxxXIq2u' },
      { label: 'arXiv', url: 'https://arxiv.org/abs/2601.12538' },
      { label: 'Project', url: 'https://github.com/weitianxin/Awesome-Agentic-Reasoning' },
    ],
  },
  {
    title: 'ShortageSim: Simulating Drug Shortages under Information Asymmetry',
    authors: 'Mingxuan Cui*, Yilan Jiang*, <strong>Duo Zhou*</strong>, Cheng Qian, Yuji Zhang<sup>†</sup>, Qiong Wang<sup>†</sup>',
    venue: 'Proceedings of the AAAI Conference on Artificial Intelligence Vol. 40, No. 45, pp. 38321-38330',
    venueShort: "AAAI '26 Oral",
    year: '2026',
    links: [
      { label: 'Paper', url: 'https://ojs.aaai.org/index.php/AAAI/article/view/41172' },
      { label: 'Code', url: 'https://github.com/Lemutisme/ShortageSim' },
      { label: 'Project', url: '/projects/shortagesim/' },
    ],
  },
  {
    title: 'Clip-and-Verify: Linear Constraint-Driven Domain Clipping for Accelerating Neural Network Verification',
    authors: '<strong>Duo Zhou*</strong>, Jorge Chavez*, Hesun Chen, Grani A. Hanasusanto, Huan Zhang',
    venue: 'Advances in Neural Information Processing Systems 38, 174849-174895',
    venueShort: "NeurIPS '25",
    year: '2025',
    links: [
      { label: 'Paper', url: 'https://neurips.cc/virtual/2025/poster/118862' },
      { label: 'Code', url: 'https://github.com/Verified-Intelligence/Clip_and_Verify' },
      { label: 'Project', url: '/projects/neural-network-verification/' },
    ],
  },
  {
    title: 'Scalable Neural Network Verification with Branch-and-bound Inferred Cutting Planes',
    authors: '<strong>Duo Zhou</strong>, Christopher Brix, Grani A. Hanasusanto, Huan Zhang',
    venue: 'Advances in Neural Information Processing Systems 37, 29324-29353',
    venueShort: "NeurIPS '24",
    year: '2024',
    links: [
      { label: 'Paper', url: 'https://proceedings.neurips.cc/paper_files/paper/2024/hash/33d93e4dc57453e7667b20f62e7c0681-Abstract-Conference.html' },
      { label: 'Code', url: 'https://github.com/Lemutisme/BICCOS' },
      { label: 'Project', url: '/projects/neural-network-verification/' },
    ],
  },
  {
    title: 'Distributionally Robust Path Integral Control',
    authors: 'Hyuk Park, <strong>Duo Zhou</strong>, Grani A. Hanasusanto, Takashi Tanaka',
    venue: 'American Control Conference, pp. 1164-1171',
    venueShort: "ACC '24",
    year: '2024',
    links: [
      { label: 'Paper', url: 'https://ieeexplore.ieee.org/abstract/document/10644179' },
      { label: 'Code', url: 'https://github.com/Lemutisme/Distributionally-Robust-Path-Integral-Control' },
      { label: 'Project', url: '/projects/distributionally-robust-control/' },
    ],
  },
  {
    title: 'An Adaptive and Dynamical Neural Network for Machine Remaining Useful Life Prediction',
    authors: 'Ruibing Jin*, <strong>Duo Zhou*</strong>, Min Wu, Xiaoli Li, Zhenghua Chen',
    venue: 'IEEE Transactions on Industrial Informatics 20(2), 1093-1102',
    venueShort: 'IEEE TII',
    year: '2024',
    links: [
      { label: 'Paper', url: 'https://ieeexplore.ieee.org/abstract/document/10065450' },
    ],
  },
];

export const honorsData: string[] = [
  'Winner of both the Regular and Extended tracks at VNN-COMP 2026.',
  'Winner of both the Regular and Extended tracks at VNN-COMP 2025.',
  'Winner of both the Regular and Extended tracks at VNN-COMP 2024.',
  'First-Class Scholarship for the Graduating Class, 2021.',
  'Meritorious Winner, Mathematical Contest in Modeling and Interdisciplinary Contest in Modeling, 2020.',
  'Provincial First Prize, Contemporary Undergraduate Mathematical Contest in Modeling, 2019.',
];

export const servicesData: string[] = [
  'Session Chair: Informs, EMNLP.',
  'Reviewer: JMLR, NeurIPS, ICLR, ICML, AAAI, IJCAI, KDD, and ARR.',
];
