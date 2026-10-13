import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card"
import type { Dataset } from "@/data/datasets"

export function DatasetCard({ dataset }: { dataset: Dataset }) {
  return (
    <Card className="hover:border-primary/50 transition-colors h-full flex flex-col">
      <CardHeader className="pb-3">
        <CardTitle className="text-lg font-bold">{dataset.name}</CardTitle>
        <div className="text-xs text-muted-foreground uppercase tracking-widest mt-1">Role</div>
        <p className="text-sm font-medium">{dataset.role}</p>
      </CardHeader>
      <CardContent className="pt-0 flex-1">
        <div className="text-xs text-muted-foreground uppercase tracking-widest mb-2 mt-4">Verified Info</div>
        <ul className="space-y-1">
          {dataset.verifiedInfo.map((info, i) => (
            <li key={i} className="text-sm flex items-start gap-2">
              <span className="text-primary mt-1">•</span> {info}
            </li>
          ))}
        </ul>
      </CardContent>
    </Card>
  )
}
