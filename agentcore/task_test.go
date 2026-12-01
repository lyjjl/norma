package agentcore

import (
	"context"
	"iter"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Autumn-27/norma/harness"
	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// TestBackgroundTaskEndToEnd proves the full Session path: a backgrounded Bash
// command is launched in one prompt, its completion notification is surfaced at
// the start of the next prompt, and Close removes the session's task directory.
func TestBackgroundTaskEndToEnd(t *testing.T) {
	dir := t.TempDir()

	turns := [][]llm.StreamEvent{
		toolTurn("b1", "Bash", `{"command":"sleep 1; echo e2e-out","run_in_background":true}`),
		textTurn("launched"), // completes prompt #1 while the task is still running
		textTurn("ack"),      // prompt #2; the notification is drained before this turn
	}
	var n int
	callModel := func(_ context.Context, _ llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		evs := turns[n]
		n++
		return func(yield func(llm.StreamEvent, error) bool) {
			for _, e := range evs {
				if !yield(e, nil) {
					return
				}
			}
		}
	}

	sess := NewSession(Options{
		SystemPrompt:   []string{"go"},
		Tools:          []tool.CoreTool{tool.NewBash()},
		PermissionMode: permission.ModeBypass,
		WorkingDir:     dir,
		Deps:           harness.QueryDeps{CallModel: callModel},
	})

	// The task tools are auto-registered alongside Bash.
	for _, name := range []string{"TaskOutput", "TaskStop", "TaskList", "Monitor"} {
		if _, ok := sess.registry.Get(name); !ok {
			t.Fatalf("expected %s tool to be registered", name)
		}
	}

	// Prompt #1: launch the background command.
	var launchText string
	for ev := range mustEvents(t, sess, "start the scan") {
		if ev.Kind == harness.KindToolResult {
			launchText = ev.ToolResult.Content[0].Text
		}
	}
	if !strings.Contains(launchText, "background") {
		t.Fatalf("expected background launch result, got %q", launchText)
	}

	// The session's task temp dir exists while the task runs.
	taskDir := filepath.Join(os.TempDir(), "norma", sess.SessionID())
	if _, err := os.Stat(taskDir); err != nil {
		t.Fatalf("task dir should exist: %v", err)
	}

	// Wait for the command to finish so its notification is queued.
	time.Sleep(1500 * time.Millisecond)

	// Prompt #2: the completion notification is injected before the new turn.
	for range mustEvents(t, sess, "anything new?") {
	}
	var found bool
	for _, m := range sess.Messages() {
		if strings.Contains(m.Text(), "<task-notification>") && strings.Contains(m.Text(), "completed") {
			found = true
		}
	}
	if !found {
		t.Fatal("background completion notification was not surfaced into the conversation")
	}

	// Close removes the task directory.
	if err := sess.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := os.Stat(taskDir); !os.IsNotExist(err) {
		t.Fatalf("task dir should be removed after Close: %v", err)
	}
}

func mustEvents(t *testing.T, s *Session, input string) iter.Seq[harness.Event] {
	t.Helper()
	return func(yield func(harness.Event) bool) {
		for ev, err := range s.Prompt(context.Background(), input) {
			if err != nil {
				t.Fatalf("prompt err: %v", err)
			}
			if !yield(ev) {
				return
			}
		}
	}
}

func TestTaskExternalNotificationNextPromptOnce(t *testing.T) {
	var requests [][]llm.Message
	callModel := func(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
		requests = append(requests, append([]llm.Message(nil), req.Messages...))
		return func(yield func(llm.StreamEvent, error) bool) {
			for _, event := range textTurn("ack") {
				if !yield(event, nil) {
					return
				}
			}
		}
	}
	sess := NewSession(Options{Tools: []tool.CoreTool{}, Deps: harness.QueryDeps{CallModel: callModel}})
	t.Cleanup(func() { _ = sess.Close() })
	if sess.tasks == nil {
		t.Fatal("background task manager not created")
	}
	for range mustEvents(t, sess, "first") {
	}
	note := tool.Notification{TaskID: "remote-1", Kind: tool.KindBash, Status: tool.TaskCompleted, Summary: "remote task finished"}
	sess.tasks.EnqueueExternalNotification(note)
	for range mustEvents(t, sess, "second") {
	}
	for range mustEvents(t, sess, "third") {
	}
	if len(requests) != 3 {
		t.Fatalf("model calls = %d, want 3", len(requests))
	}
	for i, want := range []int{0, 1, 1} {
		count := 0
		for _, msg := range requests[i] {
			count += strings.Count(msg.Text(), "<task-notification>")
		}
		if count != want {
			t.Fatalf("prompt %d has %d notifications, want %d", i+1, count, want)
		}
	}
	second := requests[1]
	if len(second) < 2 || second[len(second)-2].Text() != note.String() || second[len(second)-1].Text() != "second" {
		t.Fatalf("notification not immediately before next user prompt: %+v", second)
	}
}

func TestTaskHostToolsRemainRegisteredWithManager(t *testing.T) {
	names := []string{"TaskOutput", "TaskStop", "TaskList", "Monitor"}
	for _, suppliedName := range names {
		t.Run(suppliedName, func(t *testing.T) {
			hostTool := tool.Build(tool.Spec{Name: suppliedName, Description: "host executor", Schema: map[string]any{"type": "object"}})
			sess := NewSession(Options{Tools: []tool.CoreTool{hostTool}})
			t.Cleanup(func() { _ = sess.Close() })
			if sess.tasks == nil {
				t.Fatal("background task manager not created")
			}
			registered, ok := sess.registry.Get(suppliedName)
			if !ok || registered != hostTool {
				t.Fatalf("registered %s = %T, want host tool", suppliedName, registered)
			}
			want := []string{suppliedName}
			for _, name := range names {
				if name != suppliedName {
					want = append(want, name)
				}
			}
			registeredTools := sess.registry.List()
			if len(registeredTools) != len(want) {
				t.Fatalf("registered %d tools, want %d", len(registeredTools), len(want))
			}
			for i, name := range want {
				if registeredTools[i].Name() != name {
					t.Fatalf("tool %d = %s, want %s", i, registeredTools[i].Name(), name)
				}
			}
		})
	}
}

func TestTaskBuiltinsKeepDefaultOrder(t *testing.T) {
	sess := NewSession(Options{Tools: []tool.CoreTool{}})
	t.Cleanup(func() { _ = sess.Close() })
	if sess.tasks == nil {
		t.Fatal("background task manager not created")
	}
	want := []string{"TaskOutput", "TaskStop", "TaskList", "Monitor"}
	registeredTools := sess.registry.List()
	if len(registeredTools) != len(want) {
		t.Fatalf("registered %d tools, want %d", len(registeredTools), len(want))
	}
	for i, name := range want {
		if registeredTools[i].Name() != name {
			t.Fatalf("tool %d = %s, want %s", i, registeredTools[i].Name(), name)
		}
	}
}

func TestTaskToolRegistrationDoesNotMutateHostBackingSlice(t *testing.T) {
	host := tool.Build(tool.Spec{Name: "TaskList"})
	allTools := []tool.CoreTool{
		host,
		tool.Build(tool.Spec{Name: "sentinel-1"}),
		tool.Build(tool.Spec{Name: "sentinel-2"}),
		tool.Build(tool.Spec{Name: "sentinel-3"}),
		tool.Build(tool.Spec{Name: "sentinel-4"}),
	}
	want := append([]tool.CoreTool(nil), allTools[1:]...)
	sess := NewSession(Options{Tools: allTools[:1]})
	t.Cleanup(func() { _ = sess.Close() })
	for i, sentinel := range want {
		if allTools[i+1] != sentinel {
			t.Fatalf("caller tool %d replaced by %s", i+1, allTools[i+1].Name())
		}
	}
}

func TestTaskConcurrentSessionsPreserveHostTools(t *testing.T) {
	allTools := []tool.CoreTool{
		tool.Build(tool.Spec{Name: "TaskList"}),
		tool.Build(tool.Spec{Name: "sentinel-1"}),
		tool.Build(tool.Spec{Name: "sentinel-2"}),
		tool.Build(tool.Spec{Name: "sentinel-3"}),
		tool.Build(tool.Spec{Name: "sentinel-4"}),
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sess := NewSession(Options{Tools: allTools[:1]})
			_ = sess.Close()
		}()
	}
	wg.Wait()
}
