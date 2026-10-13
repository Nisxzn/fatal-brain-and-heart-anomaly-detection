import { REFERENCES } from "@/data/references"
import { BookOpen } from "lucide-react"

export function ReferenceList() {
  return (
    <div className="bg-muted/10 border rounded-lg p-6 md:p-8">
      <div className="flex items-center gap-3 mb-6 border-b pb-4">
        <BookOpen className="w-5 h-5 text-muted-foreground" />
        <h3 className="text-lg font-bold">Project References</h3>
      </div>
      <div className="space-y-4">
        {REFERENCES.map((ref, i) => (
          <div key={i} className="text-sm text-muted-foreground pl-4 border-l-2 border-muted-foreground/30 hover:border-primary hover:text-foreground transition-colors cursor-default">
            {ref}
          </div>
        ))}
      </div>
    </div>
  )
}
