import { LIMITATIONS, FUTURE_DIRECTIONS } from "@/data/research"
import { AlertTriangle, Lightbulb } from "lucide-react"

export function LimitationCard() {
  return (
    <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
      <div className="bg-destructive/10 border border-destructive/20 rounded-lg p-6">
        <div className="flex items-center gap-3 mb-6">
          <AlertTriangle className="w-6 h-6 text-destructive" />
          <h3 className="text-xl font-bold">Research Limitations</h3>
        </div>
        <ul className="space-y-3">
          {LIMITATIONS.map((limit, i) => (
            <li key={i} className="flex items-start gap-3 text-sm text-foreground/80">
              <span className="text-destructive font-bold mt-0.5">•</span> {limit}
            </li>
          ))}
        </ul>
      </div>

      <div className="bg-primary/5 border border-primary/20 rounded-lg p-6">
        <div className="flex items-center gap-3 mb-6">
          <Lightbulb className="w-6 h-6 text-primary" />
          <h3 className="text-xl font-bold">Future Directions</h3>
        </div>
        <ul className="space-y-3">
          {FUTURE_DIRECTIONS.map((direction, i) => (
            <li key={i} className="flex items-start gap-3 text-sm text-foreground/80">
              <span className="text-primary font-bold mt-0.5">•</span> {direction}
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}
