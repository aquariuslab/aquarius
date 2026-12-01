# Aquarius Native C/C++ Shared Library & Host Example Makefile (`S07` / `S14`)
# Builds `lib/libaquarius.dylib` on macOS (`arm64`/`x86_64`) and `lib/libaquarius.so` on Linux.

CXX      ?= c++
CC       ?= cc
UNAME_S  := $(shell uname -s)
INC_DIR  := ../include
LIB_DIR  := ../lib
BIN_DIR  := ../bin

CXXFLAGS := -O3 -std=c++17 -fPIC -Wall -Wextra -I$(INC_DIR)
CFLAGS   := -O3 -std=c11 -Wall -Wextra -I$(INC_DIR)

ifeq ($(UNAME_S),Darwin)
  SHARED_LIB   := $(LIB_DIR)/libaquarius.dylib
  SHARED_FLAGS := -dynamiclib -install_name @rpath/libaquarius.dylib
  APP_LDFLAGS  := -L$(LIB_DIR) -laquarius -Wl,-rpath,@executable_path/../lib
else
  SHARED_LIB   := $(LIB_DIR)/libaquarius.so
  SHARED_FLAGS := -shared -Wl,-soname,libaquarius.so -ldl
  APP_LDFLAGS  := -L$(LIB_DIR) -laquarius -Wl,-rpath,'$$ORIGIN/../lib'
endif

EXAMPLE_BIN := $(BIN_DIR)/native_c_app

.PHONY: all lib app clean

all: lib app

lib: $(SHARED_LIB)

app: $(EXAMPLE_BIN)

$(SHARED_LIB): aquarius_c_sdk.cpp $(INC_DIR)/aquarius.h
	@mkdir -p $(LIB_DIR)
	$(CXX) $(CXXFLAGS) $(SHARED_FLAGS) aquarius_c_sdk.cpp -o $(SHARED_LIB)

$(EXAMPLE_BIN): ../examples/native_c_app.c $(SHARED_LIB) $(INC_DIR)/aquarius.h
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) ../examples/native_c_app.c $(APP_LDFLAGS) -o $(EXAMPLE_BIN)

clean:
	rm -f $(LIB_DIR)/libaquarius.dylib $(LIB_DIR)/libaquarius.so $(EXAMPLE_BIN)
