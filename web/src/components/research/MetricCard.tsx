import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card"
import type { MetricGroup } from "@/data/metrics"
import { AlertCircle } from "lucide-react"

export function MetricCard({ group }: { group: MetricGroup }) {
  return (
    <Card className="hover:border-primary/50 transition-colors">
      <CardHeader className="pb-3 border-b border-border/50 bg-muted/10">
        <CardTitle className="text-md font-bold">{group.category}</CardTitle>
      </CardHeader>
      <CardContent className="pt-4">
        {group.contextLabel && (
          <div className="flex items-start gap-2 text-xs text-muted-foreground mb-4 bg-muted/30 p-2 rounded">
            <AlertCircle className="w-4 h-4 shrink-0 text-ai mt-0.5" />
            <p>{group.contextLabel}</p>
          </div>
        )}
        <div className="grid grid-cols-2 gap-4">
          {group.metrics.map((metric, i) => (
            <div key={i}>
              <div className="text-[10px] uppercase tracking-widest text-muted-foreground mb-1">{metric.label}</div>
              <div className="text-2xl font-mono font-bold text-foreground">{metric.value}</div>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  )
}
