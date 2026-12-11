from typing import Literal, Optional
# pyrefly: ignore[missing-import]
from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class SearchPlan(BaseModel):
    """Structured search parameters drafted (and optionally broadened) before fetching."""

    title_variants: list[str] = Field(description="Job title variants to query.")
    location: str = Field(description="Normalized location for the jobs API.")
    date_range_days: int = Field(default=30, ge=1, description="Lookback window in days.")
    target_count: int = Field(default=50, ge=1, description="Target number of postings to fetch.")
    broadening_note: Optional[str] = Field(
        default=None,
        description="Explanation of what was broadened on a retry, if any.",
    )


class JobPosting(BaseModel):
    """Normalized job posting returned by the jobs API tool."""

    id: str = Field(description="Unique posting identifier for deduplication.")
    title: str
    company: str
    location: str
    description: str
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_period: Optional[str] = None
    currency: Optional[str] = None
    posted_at: Optional[str] = None
    url: Optional[str] = None


class Insight(BaseModel):
    """A single evidence-backed market finding with confidence and sample size."""

    finding: str = Field(description="Specific market finding backed by postings.")
    confidence: ConfidenceLevel = Field(description="High, Medium, or Low evidence strength.")
    posting_count: int = Field(ge=0, description="Number of postings supporting this insight.")


class Recommendations(BaseModel):
    """Actionable guidance for the client's job description and compensation."""

    suggested_title: str = Field(description="Recommended job title to use in the posting.")
    salary_band: str = Field(description="Recommended pay band in one currency and period.")
    top_skills: list[str] = Field(description="Top skills to lead the job description with.")


class HiringOutlook(BaseModel):
    """Overall market difficulty assessment with a concise justification."""

    label: HiringOutlookLabel = Field(description="Favourable, Competitive, or Hard to fill.")
    reason: str = Field(description="One-line reason supporting the outlook label.")


class RunNotes(BaseModel):
    """Audit trail of clarifications, sample size, and assumptions made during the run."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_analysed: int = Field(ge=0)
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured talent market brief delivered to the customer success manager."""

    summary: str = Field(description="2-3 sentences summarizing the market for this role and location.")
    insights: list[Insight] = Field(description="Evidence-backed findings with confidence tags.")
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
