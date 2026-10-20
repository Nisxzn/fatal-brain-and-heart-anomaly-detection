import { Heart, Brain, Film, Sparkles } from "lucide-react"

export function About() {
  const capabilities = [
    {
      title: "Fetal Heart Ultrasound",
      description: "Cardiac 4-chamber view analysis, structural classification, and automated cardiac region localization.",
      icon: Heart
    },
    {
      title: "Fetal Brain Ultrasound",
      description: "Anatomical plane classification (transventricular, transthalamic) and cranial morphology assessment.",
      icon: Brain
    },
    {
      title: "Cardiac Video Analysis",
      description: "Multi-frame cine sequence processing with temporal aggregation across the cardiac cycle.",
      icon: Film
    },
    {
      title: "Explainable AI (Grad-CAM)",
      description: "Feature attribution heatmaps and visual activation mapping to elucidate model attention areas.",
      icon: Sparkles
    }
  ]

  return (
    <div className="max-w-3xl mx-auto space-y-12 pb-16">
      {/* Header */}
      <div className="space-y-2 pt-2">
        <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-foreground">
          About FetalSense AI
        </h1>
        <p className="text-[15px] sm:text-base text-muted-foreground leading-relaxed max-w-xl">
          An AI-assisted platform engineered for precise analysis of fetal ultrasound scans and echocardiography cine sequences.
        </p>
      </div>

      {/* Product Overview */}
      <div className="p-5 bg-card border border-border rounded-lg space-y-2.5">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Platform Identity
        </h2>
        <p className="text-[14.5px] text-foreground/90 leading-relaxed">
          FetalSense AI combines deep learning computer vision architectures with explainable AI to assist researchers and clinicians in exploring fetal anatomical structures. The system integrates classification, semantic segmentation, and temporal aggregation pipelines into a unified, minimal research interface.
        </p>
      </div>

      {/* Core Capabilities Grid */}
      <div className="space-y-4">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Core Capabilities
        </h2>
        <div className="grid sm:grid-cols-2 gap-4">
          {capabilities.map((c) => (
            <div key={c.title} className="p-5 bg-card border border-border rounded-lg space-y-2.5">
              <div className="w-8 h-8 rounded-md border border-border flex items-center justify-center text-muted-foreground">
                <c.icon className="w-4 h-4 stroke-[1.5]" />
              </div>
              <h3 className="text-lg font-semibold text-foreground">{c.title}</h3>
              <p className="text-[14px] text-muted-foreground leading-relaxed">{c.description}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Research Disclaimer */}
      <div className="p-5 bg-secondary/30 border border-border rounded-lg space-y-1.5">
        <h4 className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Research Prototype Disclaimer
        </h4>
        <p className="text-[13.5px] text-muted-foreground leading-relaxed">
          FetalSense AI is a research prototype. Its outputs are not clinically validated diagnoses and should not be used as a substitute for professional medical consultation or diagnostic decision-making.
        </p>
      </div>
    </div>
  )
}
