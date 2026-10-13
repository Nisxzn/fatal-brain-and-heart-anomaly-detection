import { CheckCircle2 } from "lucide-react"

const METHODOLOGY_STEPS = [
  { step: "01", title: "Dataset Preparation", desc: "Sourcing from FETAL PLANES DB, FeEcho4D, Fetal Brain Dataset, CARDIUM, and FOCUS." },
  { step: "02", title: "Patient/Case-Level Splitting", desc: "Rigorous splitting to ensure strictly unseen patients in validation and test sets." },
  { step: "03", title: "Preprocessing", desc: "Aspect-preserving transformations, Grayscale to 3-channel RGB, ImageNet normalization, and train-only augmentations." },
  { step: "04", title: "Segmentation", desc: "U-Net based localization of target structures (LV, MYO in cardiac datasets)." },
  { step: "05", title: "Classification", desc: "EfficientNet-B0 backbone extracting deep features for abnormality detection." },
  { step: "06", title: "Video Analysis", desc: "Uniformly sampling frames, extracting probabilities, and aggregating via temporal median." },
  { step: "07", title: "Explainability", desc: "Generating Grad-CAM heatmaps for visual interpretability (not clinical causality)." },
  { step: "08", title: "Cross-Dataset Evaluation", desc: "Evaluating generalization on the CARDIUM cohort." },
  { step: "09", title: "External Stress Testing", desc: "Assessing domain-shift robustness using the FOCUS dataset without ground-truth diagnostic labels." }
]

export function MethodologyTimeline() {
  return (
    <div className="relative border-l border-muted ml-4 md:ml-6 space-y-8 py-4">
      {METHODOLOGY_STEPS.map((item, index) => (
        <div key={index} className="relative pl-8 md:pl-10 group">
          <div className="absolute -left-4 top-0 w-8 h-8 rounded-full bg-background border-2 border-muted flex items-center justify-center group-hover:border-primary group-hover:text-primary transition-colors">
            <span className="text-[10px] font-bold font-mono">{item.step}</span>
          </div>
          <div>
            <h4 className="text-lg font-bold mb-1 flex items-center gap-2">
              {item.title}
              <CheckCircle2 className="w-4 h-4 text-primary opacity-0 group-hover:opacity-100 transition-opacity" />
            </h4>
            <p className="text-muted-foreground text-sm max-w-2xl">{item.desc}</p>
          </div>
        </div>
      ))}
    </div>
  )
}
