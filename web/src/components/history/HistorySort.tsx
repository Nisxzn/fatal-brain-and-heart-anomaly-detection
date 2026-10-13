import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { ArrowDownUp } from "lucide-react"

export type SortType = "Newest" | "Oldest" | "Confidence" | "Type"

interface HistorySortProps {
  value: SortType
  onChange: (value: SortType) => void
}

export function HistorySort({ value, onChange }: HistorySortProps) {
  return (
    <Select value={value} onValueChange={(val) => onChange(val as SortType)}>
      <SelectTrigger className="w-[160px] gap-2">
        <ArrowDownUp className="w-4 h-4 opacity-50" />
        <SelectValue placeholder="Sort by" />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value="Newest">Newest First</SelectItem>
        <SelectItem value="Oldest">Oldest First</SelectItem>
        <SelectItem value="Confidence">Confidence (High-Low)</SelectItem>
        <SelectItem value="Type">Analysis Type</SelectItem>
      </SelectContent>
    </Select>
  )
}
