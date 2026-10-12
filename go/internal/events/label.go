package events

// IsPositive is the one label definition for the project: positive = liked OR long view.
// It mirrors python/recsys/labels.py; keep the two in sync. Not "any action arrived":
// nearly every view has a play-time action.
func IsPositive(actions []Action) bool {
	for _, a := range actions {
		if (a.Type == ActionLike || a.Type == ActionLongView) && a.Value == 1 {
			return true
		}
	}
	return false
}
