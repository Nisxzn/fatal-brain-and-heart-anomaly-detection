import { motion } from "framer-motion"
import { Link } from "react-router-dom"
import { 
  Heart, 
  Brain, 
  Film, 
  Sparkles,
  ArrowRight,
  UploadCloud,
  Scale
} from "lucide-react"

export function Guide() {
  return (
    <motion.div 
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2 }}
      className="max-w-3xl mx-auto space-y-12 pb-16"
    >
      {/* Header */}
      <div className="space-y-2 pt-2">
        <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-foreground">
          Learn &amp; Documentation
        </h1>
        <p className="text-[15px] sm:text-base text-muted-foreground leading-relaxed max-w-xl">
          An overview of the machine learning pipelines, supported ultrasound formats, and guidance on interpreting AI confidence metrics.
        </p>
      </div>

      {/* Analysis Modalities */}
      <div className="space-y-4">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Analysis Capabilities
        </h2>
        
        <div className="grid sm:grid-cols-3 gap-4">
          {/* Heart */}
          <Link
            to="/analysis?mode=heart"
            className="group p-5 bg-card border border-border rounded-lg hover:border-foreground/30 transition-colors flex flex-col justify-between"
          >
            <div className="space-y-2.5">
              <div className="w-8 h-8 rounded-md border border-border flex items-center justify-center text-muted-foreground group-hover:text-foreground">
                <Heart className="w-4 h-4 stroke-[1.5]" />
              </div>
              <h3 className="text-lg font-semibold text-foreground">Fetal Heart</h3>
              <p className="text-[14px] text-muted-foreground leading-relaxed">
                Standard 4-chamber view analysis for structural screening and congenital heart anomalies.
              </p>
            </div>
            <div className="mt-4 flex items-center gap-1 text-[13px] font-medium text-muted-foreground group-hover:text-foreground">
              Analyze <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-0.5 transition-transform" />
            </div>
          </Link>

          {/* Brain */}
          <Link
            to="/analysis?mode=brain"
            className="group p-5 bg-card border border-border rounded-lg hover:border-foreground/30 transition-colors flex flex-col justify-between"
          >
            <div className="space-y-2.5">
              <div className="w-8 h-8 rounded-md border border-border flex items-center justify-center text-muted-foreground group-hover:text-foreground">
                <Brain className="w-4 h-4 stroke-[1.5]" />
              </div>
              <h3 className="text-lg font-semibold text-foreground">Fetal Brain</h3>
              <p className="text-[14px] text-muted-foreground leading-relaxed">
                Automatic anatomical plane classification and cranial morphology assessment.
              </p>
            </div>
            <div className="mt-4 flex items-center gap-1 text-[13px] font-medium text-muted-foreground group-hover:text-foreground">
              Analyze <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-0.5 transition-transform" />
            </div>
          </Link>

          {/* Video */}
          <Link
            to="/analysis?mode=video"
            className="group p-5 bg-card border border-border rounded-lg hover:border-foreground/30 transition-colors flex flex-col justify-between"
          >
            <div className="space-y-2.5">
              <div className="w-8 h-8 rounded-md border border-border flex items-center justify-center text-muted-foreground group-hover:text-foreground">
                <Film className="w-4 h-4 stroke-[1.5]" />
              </div>
              <h3 className="text-lg font-semibold text-foreground">Cardiac Video</h3>
              <p className="text-[14px] text-muted-foreground leading-relaxed">
                Multi-frame cine analysis aggregating temporal cardiac cycles into a unified confidence metric.
              </p>
            </div>
            <div className="mt-4 flex items-center gap-1 text-[13px] font-medium text-muted-foreground group-hover:text-foreground">
              Analyze <ArrowRight className="w-3.5 h-3.5 group-hover:translate-x-0.5 transition-transform" />
            </div>
          </Link>
        </div>
      </div>

      {/* Explanations & AI Highlights */}
      <div className="space-y-4">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Explainable AI (Grad-CAM)
        </h2>
        <div className="p-5 bg-card border border-border rounded-lg space-y-3">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-muted-foreground" />
            <h3 className="text-lg font-semibold text-foreground">Understanding AI Highlights</h3>
          </div>
          <p className="text-[14.5px] text-muted-foreground leading-relaxed">
            AI Highlights utilize gradient-weighted class activation mapping (Grad-CAM) to visualize the acoustic regions that contributed most to the model prediction. High activation areas illustrate the model's visual focus, serving as an interpretability aid rather than a definitive anatomical pathology contour.
          </p>
        </div>
      </div>

      {/* Input Guidance & Interpretation */}
      <div className="grid sm:grid-cols-2 gap-4">
        {/* Suitable Inputs */}
        <div className="p-5 bg-card border border-border rounded-lg space-y-3">
          <div className="flex items-center gap-2">
            <UploadCloud className="w-4 h-4 text-muted-foreground" />
            <h3 className="text-lg font-semibold text-foreground">Suitable Inputs</h3>
          </div>
          <ul className="text-[14px] text-muted-foreground space-y-2 leading-relaxed">
            <li className="flex items-start gap-2">
              <span className="text-foreground">·</span>
              <span><strong>Images:</strong> Standard PNG or JPG ultrasound scans with clear view orientation (e.g. 4-chamber heart or transventricular brain).</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="text-foreground">·</span>
              <span><strong>Videos:</strong> MP4 format with steady cine playback capturing at least one complete systolic-diastolic cycle.</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="text-foreground">·</span>
              <span><strong>Avoid:</strong> Heavy motion blur, cropped anatomy, or excessive diagnostic calipers overlaying regions of interest.</span>
            </li>
          </ul>
        </div>

        {/* Responsible Interpretation */}
        <div className="p-5 bg-card border border-border rounded-lg space-y-3">
          <div className="flex items-center gap-2">
            <Scale className="w-4 h-4 text-muted-foreground" />
            <h3 className="text-lg font-semibold text-foreground">Interpreting AI Confidence</h3>
          </div>
          <ul className="text-[14px] text-muted-foreground space-y-2 leading-relaxed">
            <li className="flex items-start gap-2">
              <span className="text-foreground">·</span>
              <span><strong>Confidence Value:</strong> Represents model certainty on the trained dataset, not the biological severity of a condition.</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="text-foreground">·</span>
              <span><strong>Uncertain Outcomes:</strong> Scans falling within borderline decision boundaries are flagged for manual clinical review.</span>
            </li>
            <li className="flex items-start gap-2">
              <span className="text-foreground">·</span>
              <span><strong>Research Scope:</strong> This prototype is intended strictly to aid workflow exploration and research.</span>
            </li>
          </ul>
        </div>
      </div>

      {/* Research Disclaimer */}
      <p className="text-xs text-muted-foreground/80 text-center">
        FetalSense AI is a research prototype. Its outputs are not clinically validated diagnoses.
      </p>
    </motion.div>
  )
}
