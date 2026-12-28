import { EN } from "../i18n/en";

/** A short message over the bottom left corner. */
export function Toast({
  text,
  alert,
  onViewQueue,
  onDismiss,
}: {
  text: string;
  alert?: boolean;
  onViewQueue?: () => void;
  onDismiss: () => void;
}) {
  return (
    <div className="say" role={alert ? "alert" : "status"}>
      <span>{text}</span>
      {onViewQueue && (
        <button type="button" onClick={onViewQueue}>
          {EN.queue.viewQueue}
        </button>
      )}
      <button type="button" onClick={onDismiss}>
        {EN.common.close}
      </button>
    </div>
  );
}
