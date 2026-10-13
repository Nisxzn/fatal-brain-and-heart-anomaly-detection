export const RESEARCH_OVERVIEW = {
  title: "FATEL RISK V2",
  subtitle: "An AI-assisted research framework for fetal heart and brain ultrasound analysis.",
  description: "This is a task-specific framework designed for evaluating targeted AI pipelines on fetal ultrasound data. It is not a universal clinical classifier.",
  heartPipeline: [
    "Anatomical Routing",
    "U-Net cardiac localization/segmentation",
    "EfficientNet-B0 cardiac classification",
    "Grad-CAM",
    "Cardiac video frame analysis"
  ],
  brainPipeline: [
    "Anatomical-plane recognition",
    "Brain subplane recognition",
    "Abnormality classification"
  ]
}

export const LIMITATIONS = [
  "Small principal CHD cohort",
  "Only 5 CHD patients in FeEcho4D",
  "Only 1 CHD patient in the frozen FeEcho4D test set",
  "Limited CHD phenotype diversity",
  "Brain dataset lacks reliable patient IDs",
  "Cardiac video experiment has limited CHD sensitivity",
  "External segmentation instability",
  "Background/context sensitivity",
  "No prospective clinical validation",
  "No independent fetal-cardiology expert comparison",
  "Not a regulatory or clinically validated system"
]

export const FUTURE_DIRECTIONS = [
  "Larger and more diverse datasets",
  "Broader CHD phenotype coverage",
  "Patient-verified datasets",
  "Improved temporal video modeling",
  "Domain generalization",
  "Improved cardiac segmentation",
  "Prospective evaluation",
  "Fetal-cardiology expert comparison"
]
