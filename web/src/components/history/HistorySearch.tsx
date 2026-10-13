import { Input } from "@/components/ui/input"
import { Search } from "lucide-react"

interface HistorySearchProps {
  value: string
  onChange: (value: string) => void
}

export function HistorySearch({ value, onChange }: HistorySearchProps) {
  return (
    <div className="relative w-full md:max-w-xs">
      <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
      <Input 
        placeholder="Search analyses..." 
        className="pl-9 w-full"
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
    </div>
  )
}
