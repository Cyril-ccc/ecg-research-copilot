import { RunDetailClient } from "@/components/RunDetailClient";

export default function RunDetailPage({ params }: { params: { runId: string } }) {
  return <RunDetailClient runId={params.runId} />;
}
