import { useState, useMemo, useEffect } from "react"
import { MOCK_HISTORY_DB } from "@/lib/mock/history"
import { HistoryList } from "@/components/history/HistoryList"
import { Search, Filter } from "lucide-react"
import { toast } from "sonner"
import { getAnalysisHistory } from "@/api/analysis"
import type { AnalysisResult } from "@/lib/mock/results"
import { motion } from "framer-motion"

export function History() {
  const [records, setRecords] = useState<AnalysisResult[]>([])
  const [loading, setLoading] = useState(true)
  const [search, setSearch] = useState("")
  const [filter, setFilter] = useState<"All" | "Heart" | "Brain" | "Video">("All")
  
  useEffect(() => {
    async function loadHistory() {
      if (import.meta.env.VITE_USE_MOCK_API === "true") {
        setRecords(MOCK_HISTORY_DB as any)
        setLoading(false)
        return
      }
      try {
        setLoading(true)
        const history = await getAnalysisHistory()
        if (history) {
          setRecords(history)
        } else {
          setRecords(MOCK_HISTORY_DB as any)
        }
      } catch (err) {
        toast.error("Failed to load analysis history")
        setRecords(MOCK_HISTORY_DB as any)
      } finally {
        setLoading(false)
      }
    }
    loadHistory()
  }, [])

  const filteredRecords = useMemo(() => {
    return records
      .filter(r => {
        const searchLower = search.toLowerCase()
        const matchSearch = r.id.toLowerCase().includes(searchLower) || r.inputType.toLowerCase().includes(searchLower) || r.prediction.toLowerCase().includes(searchLower)
        if (search && !matchSearch) return false

        if (filter !== "All") {
          if (filter === "Heart" && r.inputType !== "Cardiac Image") return false
          if (filter === "Brain" && r.inputType !== "Brain Image") return false
          if (filter === "Video" && r.inputType !== "Cardiac Video") return false
        }
        return true
      })
      .sort((a, b) => new Date(b.date).getTime() - new Date(a.date).getTime())
  }, [records, search, filter])

  return (
    <motion.div 
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="max-w-5xl mx-auto px-6 py-8"
    >
      <div className="mb-8">
        <h1 className="text-3xl font-bold tracking-tight text-foreground mb-2">Analysis History</h1>
        <p className="text-muted-foreground">Review your past ultrasound analyses and AI assessments.</p>
      </div>

      <div className="flex flex-col sm:flex-row items-center justify-between gap-4 mb-6">
        <div className="relative w-full sm:max-w-sm">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
          <input
            type="text"
            placeholder="Search analyses..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full bg-card border border-border rounded-xl pl-10 pr-4 py-2.5 text-sm outline-none focus:border-primary transition-colors"
          />
        </div>
        
        <div className="flex items-center gap-1.5 w-full sm:w-auto bg-card border border-border p-1 rounded-xl overflow-x-auto">
          <span className="text-[11px] font-medium text-muted-foreground px-2 flex items-center gap-1">
            <Filter className="w-3 h-3" /> Filter:
          </span>
          {["All", "Heart", "Brain", "Video"].map(f => (
            <button
              key={f}
              onClick={() => setFilter(f as any)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all whitespace-nowrap ${
                filter === f ? "bg-primary text-primary-foreground shadow-sm" : "text-muted-foreground hover:text-foreground"
              }`}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      {loading ? (
        <div className="text-center py-24 text-muted-foreground bg-secondary/20 border rounded-2xl border-dashed">
          Loading history...
        </div>
      ) : filteredRecords.length === 0 ? (
        <div className="text-center py-24 text-muted-foreground bg-secondary/20 border rounded-2xl border-dashed">
          No analyses found.
        </div>
      ) : (
        <HistoryList records={filteredRecords} />
      )}
    </motion.div>
  )
}
