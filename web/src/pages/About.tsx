import { Heart, Brain, Film, Sparkles, ShieldAlert } from "lucide-react"

export function About() {
  const features = [
    {
      title: "Heart Analysis",
      description: "Analyze fetal cardiac ultrasound images with AI-assisted anatomical region localization.",
      icon: Heart,
      color: "text-primary bg-primary/10"
    },
    {
      title: "Brain Analysis",
      description: "Identify fetal brain anatomical planes and predict abnormalities with high confidence.",
      icon: Brain,
      color: "text-ai bg-ai/10"
    },
    {
      title: "Cardiac Video Analysis",
      description: "Perform temporal aggregation across ultrasound frames to identify congenital heart defects (CHD).",
      icon: Film,
      color: "text-status-normal bg-status-normal/10"
    },
    {
      title: "Explainable AI",
      description: "Visualize AI attribution using Grad-CAM heatmaps to understand model focus and interpret predictions.",
      icon: Sparkles,
      color: "text-amber-500 bg-amber-500/10"
    }
  ]

  return (
    <div className="max-w-4xl mx-auto px-6 py-8">
      <div className="mb-12">
        <h1 className="text-3xl font-bold tracking-tight text-foreground mb-4">About FetalSense AI</h1>
        <p className="text-lg text-muted-foreground leading-relaxed">
          FetalSense AI is an AI-assisted platform designed to analyze fetal ultrasound images and cardiac videos, providing visual insights and model-assisted predictions for research and educational use.
        </p>
      </div>

      <div className="grid sm:grid-cols-2 gap-6 mb-12">
        {features.map(f => (
          <div key={f.title} className="p-6 bg-card border border-border rounded-[22px] shadow-sm hover:shadow-md transition-shadow">
            <div className={`w-12 h-12 rounded-xl flex items-center justify-center mb-4 ${f.color}`}>
              <f.icon className="w-6 h-6" />
            </div>
            <h3 className="text-lg font-bold text-foreground mb-2">{f.title}</h3>
            <p className="text-sm text-muted-foreground leading-relaxed">{f.description}</p>
          </div>
        ))}
      </div>

      <div className="p-6 bg-secondary/40 border border-border/60 rounded-[22px] flex items-start gap-4">
        <ShieldAlert className="w-6 h-6 text-primary shrink-0" />
        <div>
          <h4 className="font-bold text-foreground mb-1">Important Notice</h4>
          <p className="text-sm text-muted-foreground leading-relaxed">
            FetalSense AI is a research prototype. Its outputs are not clinically validated diagnoses.
          </p>
        </div>
      </div>
    </div>
  )
}
