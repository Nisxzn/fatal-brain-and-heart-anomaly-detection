export interface Dataset {
  name: string
  role: string
  verifiedInfo: string[]
  context?: string
}

export const DATASETS: Dataset[] = [
  {
    name: "FETAL PLANES DB",
    role: "Anatomical-plane recognition and routing",
    verifiedInfo: [
      "12,400 images",
      "1,792 patients"
    ]
  },
  {
    name: "FeEcho4D",
    role: "Primary cardiac dataset (Cardiac images + genuine cardiac videos)",
    verifiedInfo: [
      "Principal annotated cohort: 52 patients",
      "47 Healthy, 3 dTGA, 2 ToF",
      "3,848 ED/ES images used in the principal cardiac image experiments",
      "52 genuine cardiac videos"
    ]
  },
  {
    name: "Fetal Brain Ultrasound Dataset",
    role: "Static fetal brain abnormality classification",
    verifiedInfo: [
      "1,768 images",
      "16 nominal classes"
    ]
  },
  {
    name: "CARDIUM",
    role: "Cardiac cross-dataset evaluation",
    verifiedInfo: [
      "Selected cohort: 222 patients",
      "74 CHD, 148 Healthy"
    ]
  },
  {
    name: "FOCUS",
    role: "External domain-shift / technical robustness evaluation",
    verifiedInfo: [
      "300 PNG images"
    ]
  }
]
