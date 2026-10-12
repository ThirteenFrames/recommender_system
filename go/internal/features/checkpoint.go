package features

import (
	"bytes"
	"encoding/gob"
	"fmt"
)

// CheckpointVersion changes whenever State gains or changes what it accumulates. A
// checkpoint from another version would restore without error but with silently wrong
// state (version 1 had no Item.Hours, so 24 h item features would undercount for a day),
// so Unmarshal refuses it and the consumer must be -reset and replayed.
const CheckpointVersion = 2

type checkpoint struct {
	Version int
	State   *State
}

// Marshal serializes the state for a checkpoint. Item metadata is not included; attach it
// again with SetItemTags after Unmarshal.
func (s *State) Marshal() ([]byte, error) {
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(checkpoint{Version: CheckpointVersion, State: s}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// Unmarshal restores a state written by Marshal with the current CheckpointVersion.
func Unmarshal(b []byte, itemTag []int) (*State, error) {
	var c checkpoint
	err := gob.NewDecoder(bytes.NewReader(b)).Decode(&c)
	if err == nil && c.Version != CheckpointVersion {
		err = fmt.Errorf("version %d", c.Version)
	}
	if err != nil || c.State == nil {
		return nil, fmt.Errorf("features: checkpoint is not format version %d (%v); restart the consumer with -reset and replay",
			CheckpointVersion, err)
	}
	s := *c.State
	if s.Users == nil {
		s.Users = map[int64]*User{}
	}
	if s.Items == nil {
		s.Items = map[int64]*Item{}
	}
	for _, u := range s.Users {
		if u.Tags == nil {
			u.Tags = map[int]TagScore{}
		}
	}
	s.itemTag = itemTag
	return &s, nil
}
