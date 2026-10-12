package features

import (
	"bytes"
	"encoding/gob"
)

// Marshal serializes the state for a checkpoint. Item metadata is not included; attach it
// again with SetItemTags after Unmarshal.
func (s *State) Marshal() ([]byte, error) {
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(s); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// Unmarshal restores a state written by Marshal.
func Unmarshal(b []byte, itemTag []int) (*State, error) {
	var s State
	if err := gob.NewDecoder(bytes.NewReader(b)).Decode(&s); err != nil {
		return nil, err
	}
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
