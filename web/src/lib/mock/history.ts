import type { AnalysisResult } from "./results"
import { 
  MOCK_CARDIAC_IMAGE_RESULT,
  MOCK_BRAIN_RESULT,
  MOCK_CARDIAC_VIDEO_RESULT,
  MOCK_UNCERTAIN_RESULT
} from "./results"

// Export a larger list of history records
export const MOCK_HISTORY_DB: AnalysisResult[] = [
  MOCK_CARDIAC_IMAGE_RESULT,
  MOCK_BRAIN_RESULT,
  MOCK_CARDIAC_VIDEO_RESULT,
  MOCK_UNCERTAIN_RESULT,
  {
    ...MOCK_CARDIAC_IMAGE_RESULT,
    id: "FR-2488-CA",
    prediction: "Normal",
    probability: 95.1,
    date: new Date(Date.now() - 86400000).toISOString(), // 1 day ago
  },
  {
    ...MOCK_BRAIN_RESULT,
    id: "FR-3101-BA",
    abnormality: "Normal",
    abnormalityConfidence: 89.4,
    date: new Date(Date.now() - 86400000 * 2).toISOString(), // 2 days ago
  },
  {
    ...MOCK_CARDIAC_VIDEO_RESULT,
    id: "FR-4910-CV",
    prediction: "Normal",
    probability: 68.4,
    date: new Date(Date.now() - 86400000 * 3).toISOString(), // 3 days ago
  },
  {
    ...MOCK_CARDIAC_IMAGE_RESULT,
    id: "FR-2487-CA",
    status: "failed",
    prediction: "Failed",
    probability: 0,
    date: new Date(Date.now() - 86400000 * 4).toISOString(), // 4 days ago
  }
]
