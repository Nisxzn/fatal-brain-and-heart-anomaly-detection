import { ShieldAlert } from "lucide-react"

export function ResearchDisclaimer() {
  return (
    <div className="mt-24 p-6 bg-muted/30 border rounded-lg flex flex-col md:flex-row items-center md:items-start gap-4 text-sm text-muted-foreground max-w-4xl mx-auto mb-12">
      <ShieldAlert className="w-8 h-8 shrink-0 text-status-abnormal" />
      <div>
        <p className="font-semibold text-foreground mb-1">Research Disclaimer</p>
        <p>
          FATEL RISK V2 is a research prototype for AI-assisted fetal ultrasound analysis. 
          Its outputs are not clinically validated diagnoses and should not be used as a substitute 
          for professional medical assessment.
        </p>
      </div>
    </div>
  )
}
