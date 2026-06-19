"""Pre-registered verdict logic (spec §5)."""
import numpy as np
import config


def alignment(drive, neg_grad):
    """Compute alignment statistics between drive and negative gradient.

    Args:
        drive: Array of drive values.
        neg_grad: Array of negative gradient values.

    Returns:
        dict with 'sign_match' (fraction of matching signs) and 'pearson' (Pearson correlation).
    """
    drive = np.asarray(drive, float)
    neg_grad = np.asarray(neg_grad, float)
    sign_match = float(np.mean(np.sign(drive) == np.sign(neg_grad)))
    a = drive - drive.mean()
    b = neg_grad - neg_grad.mean()
    rho = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    return {"sign_match": sign_match, "pearson": rho}


def _within(loss, ref, tol=config.TOL_REL):
    """Check if loss is within relative tolerance of reference."""
    return loss <= ref * (1.0 + tol)


def classify(r):
    """Classify experimental results into verdict categories.

    Returns one of:
    - "PASS": colocated matches baseline, survives non-idealities, pure, and aligned.
    - "BOUNDARY": in-situ works but colocated fails.
    - "FORECLOSE": even in-situ cannot train.
    - "AMBIGUOUS": all other cases.

    Args:
        r: dict with offline_loss, insitu_loss, colocated_loss, colocated_loss_nonideal,
           align_sign, align_rho, colocated_pure (bool).

    Returns:
        str verdict.
    """
    insitu_ok = _within(r["insitu_loss"], r["offline_loss"])
    if not insitu_ok:
        return "FORECLOSE"
    aligned = (r["align_sign"] >= config.SIGN_MATCH_MIN
               and r["align_rho"] >= config.RHO_MIN)
    colocated_ok = _within(r["colocated_loss"], r["offline_loss"])
    colocated_ok_nonideal = _within(r["colocated_loss_nonideal"], r["offline_loss"])
    if colocated_ok and colocated_ok_nonideal and aligned and r["colocated_pure"]:
        return "PASS"
    if colocated_ok and aligned and not colocated_ok_nonideal:
        return "AMBIGUOUS"
    if colocated_ok and not r["colocated_pure"]:
        return "AMBIGUOUS"
    if not colocated_ok and not colocated_ok_nonideal:
        return "BOUNDARY"
    return "AMBIGUOUS"
