CC      ?= gcc
CFLAGS  := -std=c11 -O3 -fopenmp -Wall -Wextra -Wshadow -Iinclude
LDFLAGS := -fopenmp -lm

BIN_DIR := bin
OBJ_DIR := build

CORE_SRCS := src/common.c src/quant.c src/rtrl.c src/delta.c src/pkm.c src/hippocampus.c src/bpe.c src/model.c
CORE_OBJS := $(patsubst src/%.c,$(OBJ_DIR)/%.o,$(CORE_SRCS))

.PHONY: all clean dirs gate1 gate2 gate3 gate4 gate6a bench

all: dirs $(BIN_DIR)/gate1_rtrl $(BIN_DIR)/gate2_pkm $(BIN_DIR)/hope $(BIN_DIR)/gate_v06a $(BIN_DIR)/gate4_semantic $(BIN_DIR)/bench_vs_transformer

dirs:
	@mkdir -p $(BIN_DIR) $(OBJ_DIR)

$(OBJ_DIR)/%.o: src/%.c | dirs
	$(CC) $(CFLAGS) -c $< -o $@

$(BIN_DIR)/gate1_rtrl: tests/gate1_rtrl.c $(OBJ_DIR)/common.o $(OBJ_DIR)/quant.o $(OBJ_DIR)/rtrl.o | dirs
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/gate2_pkm: tests/gate2_pkm.c $(OBJ_DIR)/common.o $(OBJ_DIR)/pkm.o | dirs
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/hope: src/main.c $(CORE_OBJS) | dirs
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/gate_v06a: tests/gate_v06a.c $(CORE_OBJS) | dirs
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/gate4_semantic: tests/gate4_semantic.c $(CORE_OBJS) | dirs
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(BIN_DIR)/bench_vs_transformer: tests/bench_vs_transformer.c $(CORE_OBJS) | dirs
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

gate1: $(BIN_DIR)/gate1_rtrl
	./$(BIN_DIR)/gate1_rtrl

gate2: $(BIN_DIR)/gate2_pkm
	./$(BIN_DIR)/gate2_pkm

gate3: $(BIN_DIR)/hope
	./$(BIN_DIR)/hope

gate4: $(BIN_DIR)/gate4_semantic
	./$(BIN_DIR)/gate4_semantic

gate6a: $(BIN_DIR)/gate_v06a
	./$(BIN_DIR)/gate_v06a

bench: $(BIN_DIR)/bench_vs_transformer
	./$(BIN_DIR)/bench_vs_transformer

clean:
	rm -rf $(BIN_DIR) $(OBJ_DIR)
