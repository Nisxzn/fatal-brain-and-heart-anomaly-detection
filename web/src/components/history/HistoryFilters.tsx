import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"

export type FilterState = {
  type: string
  status: string
  prediction: string
}

interface HistoryFiltersProps {
  filters: FilterState
  onChange: (filters: FilterState) => void
}

export function HistoryFilters({ filters, onChange }: HistoryFiltersProps) {
  return (
    <div className="flex flex-wrap gap-4">
      <Select value={filters.type} onValueChange={(val) => onChange({ ...filters, type: val })}>
        <SelectTrigger className="w-[140px]">
          <SelectValue placeholder="Type" />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="All">All Types</SelectItem>
          <SelectItem value="Cardiac Image">Cardiac Image</SelectItem>
          <SelectItem value="Cardiac Video">Cardiac Video</SelectItem>
          <SelectItem value="Brain Image">Brain Image</SelectItem>
        </SelectContent>
      </Select>

      <Select value={filters.status} onValueChange={(val) => onChange({ ...filters, status: val })}>
        <SelectTrigger className="w-[140px]">
          <SelectValue placeholder="Status" />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="All">All Statuses</SelectItem>
          <SelectItem value="completed">Completed</SelectItem>
          <SelectItem value="processing">Processing</SelectItem>
          <SelectItem value="uncertain">Uncertain</SelectItem>
          <SelectItem value="failed">Failed</SelectItem>
        </SelectContent>
      </Select>

      <Select value={filters.prediction} onValueChange={(val) => onChange({ ...filters, prediction: val })}>
        <SelectTrigger className="w-[140px]">
          <SelectValue placeholder="Prediction" />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="All">All Predictions</SelectItem>
          <SelectItem value="Normal">Normal</SelectItem>
          <SelectItem value="CHD">CHD</SelectItem>
          <SelectItem value="Abnormal">Abnormal</SelectItem>
          <SelectItem value="Uncertain">Uncertain</SelectItem>
        </SelectContent>
      </Select>
    </div>
  )
}
