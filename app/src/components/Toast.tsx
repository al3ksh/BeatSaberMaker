import { X } from "lucide-react";
import type React from "react";
import { EN } from "../i18n/en";

/** A short message that slides in at the top right. */
export function Toast({
  text,
  detail,
  cover,
  alert,
  action,
  onAction,
  onDismiss,
}: {
  text: string;
  detail?: string;
  cover?: React.ReactNode;
  alert?: boolean;
  action?: string;
  onAction?: () => void;
  onDismiss: () => void;
}) {
  return (
    <div className="toast" role={alert ? "alert" : "status"}>
      {cover}
      <span>
        <b>{text}</b>
        {detail && <small>{detail}</small>}
      </span>
      {onAction && (
        <button type="button" className="btn small" onClick={onAction}>
          {action}
        </button>
      )}
      <button type="button" className="mini" aria-label={EN.common.close} onClick={onDismiss}>
        <X />
      </button>
    </div>
  );
}
