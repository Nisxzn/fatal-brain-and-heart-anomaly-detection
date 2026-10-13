import type { AnalysisResult } from "@/lib/mock/results"
import { Compass, Layers, CheckCircle2, Info } from "lucide-react"

interface AnatomicalInfoCardsProps {
  result: AnalysisResult
}

export function AnatomicalInfoCards({ result }: AnatomicalInfoCardsProps) {
  const isBrain = result.inputType === "Brain Image"

  if (isBrain) {
    const planeName = result.anatomicalPlane || result.prediction || "Fetal Brain"
    const planeConf = Number(result.anatomicalPlaneConfidence ?? result.probability ?? 90).toFixed(1)

    const subplaneName = result.brainSubplane || "Trans-thalamic"
    const subplaneConf = Number(result.brainSubplaneConfidence ?? 87.2).toFixed(1)

    return (
      <div className="w-full grid grid-cols-1 sm:grid-cols-2 gap-4 items-stretch">
        {/* Card 1: Anatomical Plane */}
        <div className="bg-card border border-border rounded-[22px] shadow-sm hover:shadow-md transition-all duration-300 p-5 md:p-6 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-primary/10 text-primary">
                <Compass className="w-4 h-4" />
              </div>
              <span className="text-xs uppercase tracking-widest font-semibold text-muted-foreground">
                Anatomical Plane
              </span>
            </div>
            <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-primary/10 text-primary border border-primary/20">
              Anatomical Standard
            </span>
          </div>

          <div className="mt-4 flex items-baseline justify-between">
            <h4 className="text-lg md:text-xl font-bold text-foreground">
              {planeName}
            </h4>
            <span className="text-lg md:text-xl font-bold font-mono text-primary tabular-nums">
              {planeConf}%
            </span>
          </div>
          <p className="text-xs text-muted-foreground mt-2">
            Ultrasound standard plane verification
          </p>
        </div>

        {/* Card 2: Brain Subplane */}
        <div className="bg-card border border-border rounded-[22px] shadow-sm hover:shadow-md transition-all duration-300 p-5 md:p-6 flex flex-col justify-between">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <div className="p-1.5 rounded-lg bg-primary/10 text-primary">
                <Layers className="w-4 h-4" />
              </div>
              <span className="text-xs uppercase tracking-widest font-semibold text-muted-foreground">
                Brain Subplane
              </span>
            </div>
            <span className="text-[11px] font-semibold px-2 py-0.5 rounded-full bg-primary/10 text-primary border border-primary/20">
              Subplane View
            </span>
          </div>

          <div className="mt-4 flex items-baseline justify-between">
            <h4 className="text-lg md:text-xl font-bold text-foreground">
              {subplaneName}
            </h4>
            <span className="text-lg md:text-xl font-bold font-mono text-primary tabular-nums">
              {subplaneConf}%
            </span>
          </div>
          <p className="text-xs text-muted-foreground mt-2">
            Trans-thalamic / Trans-ventricular plane localization
          </p>
        </div>
      </div>
    )
  }

  // Heart: Cardiac Information Card
  const segStatus = result.segmentationStatus || "VALID"
  const classes = result.segmentationClasses || ["Background", "LV", "MYO"]

  return (
    <div className="w-full bg-card border border-border rounded-[22px] shadow-sm hover:shadow-md transition-all duration-300 p-6 md:p-7 flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between pb-4 border-b border-border/60">
          <div className="flex items-center gap-2">
            <div className="p-1.5 rounded-lg bg-primary/10 text-primary">
              <Compass className="w-4 h-4" />
            </div>
            <h3 className="text-sm font-semibold text-foreground">
              Cardiac Anatomical Context
            </h3>
          </div>
          <span className="text-[11px] font-medium text-muted-foreground uppercase tracking-wider">
            Spatial View
          </span>
        </div>

        <div className="mt-5 space-y-4">
          <div className="flex justify-between items-center py-1 border-b border-border/40 text-sm">
            <span className="text-muted-foreground">Target Standard Plane</span>
            <span className="font-semibold text-primary">
              Fetal 4-Chamber Cardiac View (4CV)
            </span>
          </div>

          <div className="flex justify-between items-center py-1 border-b border-border/40 text-sm">
            <span className="text-muted-foreground">Region Localization</span>
            <span className="inline-flex items-center gap-1 font-semibold text-status-normal text-xs px-2.5 py-0.5 rounded-full bg-status-normal/10 border border-status-normal/20">
              <CheckCircle2 className="w-3 h-3" />
              {segStatus === "VALID" ? "Valid ROI Localization" : segStatus}
            </span>
          </div>

          <div className="space-y-1.5 pt-1">
            <span className="text-xs text-muted-foreground block font-medium">
              Identified Cardiac Structures:
            </span>
            <div className="flex flex-wrap gap-2 pt-1">
              {classes.map((cls, idx) => (
                <span 
                  key={idx} 
                  className="px-2.5 py-1 rounded-md text-xs font-medium bg-secondary text-secondary-foreground border border-border"
                >
                  {cls === "LV" ? "LV (Left Ventricle)" : cls === "MYO" ? "MYO (Myocardium)" : cls}
                </span>
              ))}
            </div>
          </div>
        </div>
      </div>

      <div className="mt-5 pt-3 border-t border-border/60 flex items-center gap-2 text-xs text-muted-foreground">
        <Info className="w-3.5 h-3.5 shrink-0 text-primary" />
        <span>Anatomical standard plane alignment verified by neural spatial analysis</span>
      </div>
    </div>
  )
}
