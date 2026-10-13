export interface MetricGroup {
  category: string
  contextLabel?: string
  metrics: {
    label: string
    value: string
  }[]
}

export const EVALUATION_METRICS: MetricGroup[] = [
  {
    category: "Anatomical Plane Recognition",
    contextLabel: "Validation",
    metrics: [
      { label: "Accuracy", value: "94.21%" },
      { label: "Macro F1", value: "93.04%" }
    ]
  },
  {
    category: "Brain Abnormality Classification",
    contextLabel: "Validation",
    metrics: [
      { label: "Binary Accuracy", value: "99.24%" },
      { label: "Binary Macro F1", value: "97.94%" }
    ]
  },
  {
    category: "Cardiac Image Classifier",
    contextLabel: "FeEcho4D test (The frozen cardiac test set contains only one CHD patient.)",
    metrics: [
      { label: "Validation Accuracy", value: "91.51%" },
      { label: "Validation ROC-AUC", value: "0.9690" }
    ]
  },
  {
    category: "CARDIUM test",
    contextLabel: "Cross-dataset evaluation; CARDIUM was incorporated during development and is therefore not a completely unseen external validation dataset.",
    metrics: [
      { label: "Patient-level Accuracy", value: "81.82%" },
      { label: "Patient-level ROC-AUC", value: "0.8471" }
    ]
  },
  {
    category: "Cardiac Video",
    contextLabel: "Video experiment",
    metrics: [
      { label: "Accuracy", value: "75.00%" },
      { label: "Sensitivity", value: "0%" },
      { label: "ROC-AUC", value: "0.8571" }
    ]
  }
]
