const C={LDI:0,ADD:1,SUB:2,AND:3,XOR:4,OR:5,ADDI:6,CMPI:7,LD:8,ST:9,LDR:10,STR:11,JMP:12,JAL:13,BR:14,MISC:15},xt={BEQ:0,BNE:1,BCS:2,BCC:3},H={RET:0,MOV:1,SHR:2,SHL:3,CMP:4,HALT:5,LDROM:6},z={TERM_OUT:240,TERM_IN:241,TERM_STAT:242,PROG_ADDR:243,PROG_HI:244,PROG_LO:245},Lt=2048,xs=256,E=2048,b=240;function T(t,e,s,n=0){return(t&15)<<12|(e&3)<<10|(s&3)<<8|n&255}function ps(t,e){return(t&15)<<12|e&4095}function ce(t,e){return(C.BR&15)<<12|(t&15)<<8|e&255}function q(t,e=0,s=0){return(C.MISC&15)<<12|(e&3)<<10|(s&3)<<8|t&15}function he(t){const e=new Uint16Array(E);return t&&e.set(t.subarray(0,Math.min(t.length,E))),{rom:e,progRam:new Uint16Array(xs),ram:new Uint8Array(b),rxQueue:[],txBuffer:[],progAddr:0,progHi:0}}function Re(t,e,s=!0){const n=e&255;return n<b?t.ram[n]:n===z.TERM_IN?t.rxQueue.length===0?0:s?t.rxQueue.shift()&255:t.rxQueue[0]&255:n===z.TERM_STAT?(t.rxQueue.length>0?1:0)|2:0}function le(t,e,s){const n=e&255,r=s&255;if(n<b){t.ram[n]=r;return}if(n===z.TERM_OUT)t.txBuffer.push(r),t.onTxByte?.(r);else if(n===z.PROG_ADDR)t.progAddr=r;else if(n===z.PROG_HI)t.progHi=r;else if(n===z.PROG_LO){const c=(t.progHi&255)<<8|r;t.progRam[t.progAddr&255]=c,t.progAddr=t.progAddr+1&255}}function L(t,e){const s=/^r([0-3])$/i.exec(t.trim());if(!s)throw new Error(`Line ${e}: expected register R0..R3, got "${t}"`);return Number(s[1])}function J(t,e,s,n=!1){const r=t.trim();if(/^'.'$/.test(r))return r.charCodeAt(1);if(/^'\\n'$/.test(r))return 10;if(/^'\\r'$/.test(r))return 13;if(/^'\\0'$/.test(r))return 0;if(/^0x[0-9a-f]+$/i.test(r))return parseInt(r.slice(2),16);if(/^-?[0-9]+$/.test(r))return parseInt(r,10);if(r in e)return e[r];if(n)return 0;throw new Error(`Line ${s}: unknown symbol or number "${r}"`)}function mt(t,e){const s=t.trim();if(!s.startsWith("[")||!s.endsWith("]"))throw new Error(`Line ${e}: expected bracketed address [..], got "${s}"`);return s.slice(1,-1).trim()}function de(t){const e=[];let s="",n=!1,r="";for(let c=0;c<t.length;c++){const h=t[c];n?(s+=h,h==="\\"&&c+1<t.length?s+=t[++c]:h===r&&(n=!1)):h==='"'||h==="'"?(n=!0,r=h,s+=h):h===","?(s.trim().length>0&&e.push(s.trim()),s=""):s+=h}return s.trim().length>0&&e.push(s.trim()),e}function pe(t){let e=!1,s="";for(let n=0;n<t.length;n++){const r=t[n];if(e)r==="\\"?n++:r===s&&(e=!1);else if(r==='"'||r==="'")e=!0,s=r;else if(r===";")return t.slice(0,n)}return t}function Jt(t,e){const s=t.trim();if(!s.startsWith('"')||!s.endsWith('"'))throw new Error(`Line ${e}: expected quoted string, got "${s}"`);const n=[];for(let r=1;r<s.length-1;r++)if(s[r]==="\\"&&r+1<s.length-1){const c=s[++r];c==="n"?n.push(10):c==="r"?n.push(13):c==="t"?n.push(9):c==="0"?n.push(0):n.push(c.charCodeAt(0))}else n.push(s.charCodeAt(r)&255);return n}function ms(t,e=0){const s=t.split(/\r?\n/),n={},r=[];let c=e,h=e;for(let o=0;o<s.length;o++){const i=o+1;let _=pe(s[o]).trim();if(!_)continue;for(;;){const m=/^([A-Za-z_][A-Za-z0-9_]*)\s*:(.*)$/.exec(_);if(!m)break;n[m[1]]=c,_=m[2].trim()}if(!_)continue;const l=/^(\.?[A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$/.exec(_);if(!l)throw new Error(`Line ${i}: cannot parse "${_}"`);const S=l[1].toUpperCase(),g=(l[2]??"").trim();if(S===".ORG"){c=J(g,n,i,!1);continue}const p=g?de(g):[];r.push({lineNo:i,op:S,args:p,pc:c});let x=1;S===".DW"||S===".DB"?x=p.length:S===".ASCII"?x=Jt(g,i).length:S===".ASCIZ"&&(x=Jt(g,i).length+1),c+=x,c>h&&(h=c)}const R=Math.max(0,h-e),u=new Uint16Array(R);for(const o of r){const{lineNo:i,op:_,args:l,pc:S}=o,g=S-e;if(g<0)throw new Error(`Line ${i}: address below origin ${e}`);const p=(x,m=0)=>{u[g+m]=x&65535};switch(_){case".DW":case".DB":{for(let x=0;x<l.length;x++)p(J(l[x],n,i),x);break}case".ASCII":case".ASCIZ":{const x=Jt(l.join(", "),i);for(let m=0;m<x.length;m++)p(x[m],m);_===".ASCIZ"&&p(0,x.length);break}case"LDI":p(T(C.LDI,L(l[0],i),0,J(l[1],n,i)));break;case"ADD":p(T(C.ADD,L(l[0],i),L(l[1],i)));break;case"SUB":p(T(C.SUB,L(l[0],i),L(l[1],i)));break;case"AND":p(T(C.AND,L(l[0],i),L(l[1],i)));break;case"XOR":p(T(C.XOR,L(l[0],i),L(l[1],i)));break;case"OR":p(T(C.OR,L(l[0],i),L(l[1],i)));break;case"ADDI":p(T(C.ADDI,L(l[0],i),0,J(l[1],n,i)));break;case"CMPI":p(T(C.CMPI,L(l[0],i),0,J(l[1],n,i)));break;case"LD":{const x=L(l[0],i),m=mt(l[1],i);/^r[0-3]$/i.test(m)?p(T(C.LDR,x,L(m,i))):p(T(C.LD,x,0,J(m,n,i)));break}case"ST":{const x=L(l[0],i),m=mt(l[1],i);/^r[0-3]$/i.test(m)?p(T(C.STR,x,L(m,i))):p(T(C.ST,x,0,J(m,n,i)));break}case"LDR":p(T(C.LDR,L(l[0],i),L(mt(l[1],i),i)));break;case"STR":p(T(C.STR,L(l[0],i),L(mt(l[1],i),i)));break;case"JMP":p(ps(C.JMP,J(l[0],n,i)));break;case"JAL":case"CALL":p(ps(C.JAL,J(l[0],n,i)));break;case"BEQ":case"BZ":case"BNE":case"BNZ":case"BCS":case"BGE":case"BCC":case"BLT":{const m=J(l[0],n,i)-(S+1);if(m<-128||m>127)throw new Error(`Line ${i}: branch target "${l[0]}" out of range (rel=${m})`);const O=_==="BEQ"||_==="BZ"?xt.BEQ:_==="BNE"||_==="BNZ"?xt.BNE:_==="BCS"||_==="BGE"?xt.BCS:xt.BCC;p(ce(O,m));break}case"RET":p(q(H.RET));break;case"MOV":p(q(H.MOV,L(l[0],i),L(l[1],i)));break;case"SHR":p(q(H.SHR,L(l[0],i)));break;case"SHL":p(q(H.SHL,L(l[0],i)));break;case"CMP":p(q(H.CMP,L(l[0],i),L(l[1],i)));break;case"HALT":p(q(H.HALT));break;case"LDROM":p(q(H.LDROM,L(l[0],i)));break;case"NOP":p(q(H.MOV,0,0));break;default:throw new Error(`Line ${i}: unknown opcode "${_}"`)}}return{words:u,origin:e,labels:n}}const ue=`
; --- Boot ---
boot:
  JAL print_banner

main_loop:
  JAL print_prompt
  JAL read_line

  ; Skip leading spaces in line buffer (0x80)
  LDI R1, 0x80
  ST  R1, [0x44]
  JAL skip_spaces

  ; Empty line?
  LD  R1, [0x44]
  LDR R0, [R1]
  CMPI R0, 0
  BEQ main_loop

  ; Check if starts with digit '0'..'9' -> arithmetic expression: <a> <op> <b>
  CMPI R0, '0'
  BCC check_cmds
  CMPI R0, ':'        ; '9' + 1
  BCS check_cmds
  JMP cmd_arith

check_cmds:
  ; Dispatch on first character (e=echo, f=fib, p=peek/poke, r=run, h/?=help)
  CMPI R0, 'e'
  BEQ do_echo
  CMPI R0, 'f'
  BEQ do_fib
  CMPI R0, 'p'
  BEQ check_p
  CMPI R0, 'r'
  BEQ do_run
  CMPI R0, 'h'
  BEQ do_help
  CMPI R0, '?'
  BEQ do_help
  JMP cmd_unknown

do_echo:
  JMP cmd_echo
do_fib:
  JMP cmd_fib
do_run:
  JMP cmd_run
do_help:
  JMP cmd_help

check_p:
  ADDI R1, 1
  LDR R0, [R1]
  CMPI R0, 'e'        ; "peek"
  BEQ do_peek
  CMPI R0, 'o'        ; "poke"
  BEQ do_poke
  JMP cmd_unknown
do_peek:
  JMP cmd_peek
do_poke:
  JMP cmd_poke

; --- echo <text> ---
cmd_echo:
  JAL skip_word
  JAL skip_spaces
  LD  R1, [0x44]
echo_lp:
  LDR R0, [R1]
  CMPI R0, 0
  BEQ echo_done
  ST  R0, [0xF0]
  ADDI R1, 1
  JMP echo_lp
echo_done:
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; --- fib [n] ---
cmd_fib:
  JAL skip_word
  JAL skip_spaces
  LD  R1, [0x44]
  LDR R0, [R1]
  CMPI R0, 0
  BNE fib_has_n
  LDI R0, 14          ; default 14 terms: 0 1 1 2 3 5 8 13 21 34 55 89 144 233
  JMP fib_start
fib_has_n:
  JAL parse_num
  CMPI R0, 0
  BNE fib_start
  LDI R0, 1
fib_start:
  ST  R0, [0x4A]      ; FIB_N
  LDI R0, 0
  ST  R0, [0x48]      ; FIB_A = 0
  LDI R0, 1
  ST  R0, [0x49]      ; FIB_B = 1
fib_loop:
  LD  R0, [0x48]
  JAL print_dec
  LD  R0, [0x4A]
  ADDI R0, 255        ; N--
  ST  R0, [0x4A]
  BEQ fib_done
  LDI R0, ' '
  ST  R0, [0xF0]
  ; Step (A, B) -> (B, A + B mod 256)
  LD  R0, [0x48]
  LD  R1, [0x49]
  MOV R2, R0
  ADD R2, R1
  ST  R1, [0x48]
  ST  R2, [0x49]
  JMP fib_loop
fib_done:
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; --- peek <addr> ---
cmd_peek:
  JAL skip_word
  JAL parse_num       ; R0 = addr
  MOV R1, R0
  LDR R0, [R1]        ; R0 = MEM[addr]
  ST  R0, [0x45]
  JAL print_hex_pref
  LDI R0, ' '
  ST  R0, [0xF0]
  LDI R0, '('
  ST  R0, [0xF0]
  LD  R0, [0x45]
  JAL print_dec
  LDI R0, ')'
  ST  R0, [0xF0]
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; --- poke <addr> <val> ---
cmd_poke:
  JAL skip_word
  JAL parse_num
  ST  R0, [0x45]      ; addr
  JAL parse_num
  ST  R0, [0x46]      ; val
  LD  R1, [0x45]
  STR R0, [R1]        ; MEM[addr] = val
  LDI R0, 'o'
  ST  R0, [0xF0]
  LDI R0, 'k'
  ST  R0, [0xF0]
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; --- arithmetic: <a> <op> <b> ---
cmd_arith:
  JAL parse_num
  ST  R0, [0x45]      ; ARG1
  JAL skip_spaces
  LD  R1, [0x44]
  LDR R0, [R1]        ; OP char
  CMPI R0, 0
  BEQ arith_single
  ST  R0, [0x47]
  ADDI R1, 1
  ST  R1, [0x44]
  JAL parse_num
  ST  R0, [0x46]      ; ARG2

  LD  R0, [0x45]      ; R0 = ARG1
  LD  R1, [0x46]      ; R1 = ARG2
  LD  R2, [0x47]      ; R2 = op
  CMPI R2, '+'
  BEQ op_add
  CMPI R2, '-'
  BEQ op_sub
  CMPI R2, '^'
  BEQ op_xor
  CMPI R2, '&'
  BEQ op_and
  CMPI R2, '|'
  BEQ op_or
  JMP cmd_unknown

op_add:
  ADD R0, R1
  JMP arith_print
op_sub:
  SUB R0, R1
  JMP arith_print
op_xor:
  XOR R0, R1
  JMP arith_print
op_and:
  AND R0, R1
  JMP arith_print
op_or:
  OR  R0, R1
  JMP arith_print

arith_single:
  LD  R0, [0x45]
arith_print:
  ST  R0, [0x45]
  JAL print_dec
  LDI R0, ' '
  ST  R0, [0xF0]
  LDI R0, '('
  ST  R0, [0xF0]
  LD  R0, [0x45]
  JAL print_hex_pref
  LDI R0, ')'
  ST  R0, [0xF0]
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; --- run <hex4> [hex4 ...] -> writes user code to 0x800.. via MMIO 0xF3..0xF5 & calls JAL 0x800 ---
cmd_run:
  JAL skip_word
  LDI R0, 0
  ST  R0, [0xF3]      ; PROG_ADDR = 0
run_parse_lp:
  JAL skip_spaces
  LD  R1, [0x44]
  LDR R0, [R1]
  CMPI R0, 0
  BEQ run_exec
  ; Parse 4 hex digits -> high byte (0xF4), low byte (0xF5)
  JAL parse_hex_byte
  ST  R0, [0xF4]      ; PROG_HI
  JAL parse_hex_byte
  ST  R0, [0xF5]      ; PROG_LO (commits word & increments PROG_ADDR)
  JMP run_parse_lp
run_exec:
  ; Append safety RET (0xF000) after user words so return to monitor is guaranteed
  LDI R0, 0xF0
  ST  R0, [0xF4]
  LDI R0, 0x00
  ST  R0, [0xF5]
  JAL 0x800
  JMP main_loop

; --- help ---
cmd_help:
  JAL print_help
  JMP main_loop

cmd_unknown:
  LDI R0, '?'
  ST  R0, [0xF0]
  LDI R0, 10
  ST  R0, [0xF0]
  JMP main_loop

; ============================================================================
; Subroutines (clean 4-level NAND latch hardware call stack!)
; ============================================================================

; Read one line from TERM_IN (0xF1) into RAM 0x80..0xDF with echo & backspace
read_line:
  LDI R1, 0x80        ; buffer cursor
rl_wait:
  LD  R0, [0xF2]      ; TERM_STAT
  LDI R2, 1
  AND R0, R2
  BEQ rl_wait
  LD  R0, [0xF1]      ; TERM_IN
  ; Enter (CR=13 or LF=10)?
  CMPI R0, 13
  BEQ rl_enter
  CMPI R0, 10
  BEQ rl_enter
  ; Backspace (8 or 127)?
  CMPI R0, 8
  BEQ rl_bs
  CMPI R0, 127
  BEQ rl_bs
  ; Ignore control chars < 32
  CMPI R0, 32
  BCC rl_wait
  ; Buffer full check (0xDF)
  CMPI R1, 0xDF
  BCS rl_wait
  STR R0, [R1]
  ST  R0, [0xF0]      ; echo
  ADDI R1, 1
  JMP rl_wait
rl_bs:
  CMPI R1, 0x80
  BEQ rl_wait
  ADDI R1, 255        ; R1--
  LDI R0, 8
  ST  R0, [0xF0]
  LDI R0, ' '
  ST  R0, [0xF0]
  LDI R0, 8
  ST  R0, [0xF0]
  JMP rl_wait
rl_enter:
  LDI R0, 0
  STR R0, [R1]        ; null terminate
  LDI R0, 10
  ST  R0, [0xF0]
  RET

skip_spaces:
  LD  R1, [0x44]
ss_lp:
  LDR R0, [R1]
  CMPI R0, ' '
  BNE ss_done
  ADDI R1, 1
  JMP ss_lp
ss_done:
  ST  R1, [0x44]
  RET

skip_word:
  LD  R1, [0x44]
sw_lp:
  LDR R0, [R1]
  CMPI R0, 0
  BEQ sw_done
  CMPI R0, ' '
  BEQ sw_done
  ADDI R1, 1
  JMP sw_lp
sw_done:
  ST  R1, [0x44]
  RET

; Parse unsigned 8-bit number (decimal or 0x hex) at [0x44] -> R0
parse_num:
  JAL skip_spaces
  LD  R1, [0x44]
  LDR R0, [R1]
  CMPI R0, '0'
  BNE pn_dec
  ADDI R1, 1
  LDR R2, [R1]
  CMPI R2, 'x'
  BEQ pn_is_hex
  CMPI R2, 'X'
  BEQ pn_is_hex
  JMP pn_dec
pn_is_hex:
  ADDI R1, 1
  ST  R1, [0x44]
  LDI R0, 0
  ST  R0, [0x40]      ; acc = 0
pn_hex_lp:
  LD  R1, [0x44]
  LDR R0, [R1]
  JAL hex_nibble      ; returns 0..15 in R0, or 0xFF if not hex
  CMPI R0, 16
  BCS pn_hex_done
  LD  R2, [0x40]
  SHL R2
  SHL R2
  SHL R2
  SHL R2
  OR  R2, R0
  ST  R2, [0x40]
  LD  R1, [0x44]
  ADDI R1, 1
  ST  R1, [0x44]
  JMP pn_hex_lp
pn_hex_done:
  LD  R0, [0x40]
  RET

pn_dec:
  LDI R0, 0
  ST  R0, [0x40]      ; acc = 0
pn_dec_lp:
  LD  R1, [0x44]
  LDR R0, [R1]
  CMPI R0, '0'
  BCC pn_dec_done
  CMPI R0, ':'
  BCS pn_dec_done
  ; digit = R0 - '0'
  LDI R2, '0'
  SUB R0, R2
  ; acc = acc * 10 + digit = (acc << 3) + (acc << 1) + digit
  LD  R2, [0x40]
  SHL R2              ; 2*acc
  MOV R3, R2
  SHL R3              ; 4*acc
  SHL R3              ; 8*acc
  ADD R2, R3          ; 10*acc
  ADD R2, R0
  ST  R2, [0x40]
  ADDI R1, 1
  ST  R1, [0x44]
  JMP pn_dec_lp
pn_dec_done:
  LD  R0, [0x40]
  RET

; Parse exactly 2 hex digits at [0x44] -> R0
parse_hex_byte:
  LD  R1, [0x44]
  LDR R0, [R1]
  JAL hex_nibble
  CMPI R0, 16
  BCS phb_zero
  SHL R0
  SHL R0
  SHL R0
  SHL R0
  ST  R0, [0x4B]
  LD  R1, [0x44]
  ADDI R1, 1
  ST  R1, [0x44]
  LDR R0, [R1]
  JAL hex_nibble
  CMPI R0, 16
  BCS phb_hi_only
  LD  R2, [0x4B]
  OR  R0, R2
  LD  R1, [0x44]
  ADDI R1, 1
  ST  R1, [0x44]
  RET
phb_hi_only:
  LD  R0, [0x4B]
  RET
phb_zero:
  LDI R0, 0
  RET

; Convert ASCII char in R0 -> 0..15 in R0 (or 0xFF if invalid)
hex_nibble:
  CMPI R0, '0'
  BCC hn_bad
  CMPI R0, ':'
  BCC hn_digit
  CMPI R0, 'A'
  BCC hn_bad
  CMPI R0, 'G'
  BCC hn_upper
  CMPI R0, 'a'
  BCC hn_bad
  CMPI R0, 'g'
  BCC hn_lower
hn_bad:
  LDI R0, 0xFF
  RET
hn_digit:
  LDI R2, '0'
  SUB R0, R2
  RET
hn_upper:
  LDI R2, 55          ; 'A' - 10
  SUB R0, R2
  RET
hn_lower:
  LDI R2, 87          ; 'a' - 10
  SUB R0, R2
  RET

; Print R0 as unsigned decimal (0..255)
print_dec:
  ST  R0, [0x40]      ; rem
  LDI R1, 0
  ST  R1, [0x41]      ; printed_nonzero flag
  ; Hundreds
  LDI R2, 0
pd_100:
  LD  R0, [0x40]
  CMPI R0, 100
  BCC pd_100_out
  LDI R3, 100
  SUB R0, R3
  ST  R0, [0x40]
  ADDI R2, 1
  JMP pd_100
pd_100_out:
  CMPI R2, 0
  BEQ pd_tens_init
  LDI R0, 1
  ST  R0, [0x41]
  MOV R0, R2
  ADDI R0, '0'
  ST  R0, [0xF0]
pd_tens_init:
  LDI R2, 0
pd_10:
  LD  R0, [0x40]
  CMPI R0, 10
  BCC pd_10_out
  LDI R3, 10
  SUB R0, R3
  ST  R0, [0x40]
  ADDI R2, 1
  JMP pd_10
pd_10_out:
  CMPI R2, 0
  BNE pd_10_emit
  LD  R0, [0x41]
  CMPI R0, 0
  BEQ pd_ones
pd_10_emit:
  MOV R0, R2
  ADDI R0, '0'
  ST  R0, [0xF0]
pd_ones:
  LD  R0, [0x40]
  ADDI R0, '0'
  ST  R0, [0xF0]
  RET

; Print R0 as 0xHH
print_hex_pref:
  ST  R0, [0x42]
  LDI R0, '0'
  ST  R0, [0xF0]
  LDI R0, 'x'
  ST  R0, [0xF0]
  LD  R0, [0x42]
  SHR R0
  SHR R0
  SHR R0
  SHR R0
  JAL print_hex_nib
  LD  R0, [0x42]
  LDI R1, 0x0F
  AND R0, R1
  JAL print_hex_nib
  RET

print_hex_nib:
  CMPI R0, 10
  BCC phn_d
  ADDI R0, 55         ; 'A' - 10
  ST  R0, [0xF0]
  RET
phn_d:
  ADDI R0, '0'
  ST  R0, [0xF0]
  RET

; Print null-terminated ROM string at 12-bit address (R2:R3)
print_rom_str:
prs_lp:
  LDROM R0
  CMPI R0, 0
  BEQ prs_done
  ST  R0, [0xF0]
  ADDI R3, 1
  BNE prs_lp
  ADDI R2, 1
  JMP prs_lp
prs_done:
  RET

print_banner:
  LDI R2, 0x02        ; ROM string page at 0x200
  LDI R3, 0x00        ; str_banner
  JMP print_rom_str

print_prompt:
  LDI R2, 0x02
  LDI R3, 0x10        ; str_prompt
  JMP print_rom_str

print_help:
  LDI R2, 0x02
  LDI R3, 0x14        ; str_help
  JMP print_rom_str

.org 0x200
str_banner:
  .asciz "aquarius aq-8r\\n"
.org 0x210
str_prompt:
  .asciz "> "
.org 0x214
str_help:
  .asciz "echo | fib [n] | peek a | poke a v | a op b | run hex|asm\\n"
`,_e=ms(ue,0),xe=_e.words,kt=1,me=kt/6,fs=kt/2,us=11,ft=16,V=b*8,fe=V*4;function D(t,e){return(t+e)/3<fs?1:0}function w(t,e,s){const n=D(t,t),r=D(e,n),c=D(s,t);return D(r,c)}class Le{constructor(e){this.wordCount=E,this.bitWidth=ft,this.lastFetchAddr=0,this.lastFetchWord=0,this.biasTheta=new Float32Array(ft*E),this.programFromWords(e??new Uint16Array(E))}programFromWords(e){for(let s=0;s<E;s++){const n=s<e.length?e[s]:0;for(let r=0;r<ft;r++){const c=(n>>r&1)===1;this.biasTheta[r*E+s]=c?fs:me}}}evalProgramJunction(e,s){const n=this.biasTheta[e*E+(s&2047)];return 1/3*kt<n?1:0}readWord(e){const s=e&2047;let n=0;for(let r=0;r<ft;r++){const c=this.evalProgramJunction(r,s),h=this.evalProgramJunction(r,s^1),R=s&1;let u=R===0?w(R,c,h):w(R,h,c);for(let o=1;o<us;o++){const i=s>>o&1;u=i===0?w(i,u,0):w(i,0,u)}u&&(n|=1<<r)}return this.lastFetchAddr=s,this.lastFetchWord=n,n}readBitFullTree(e,s){const n=s&2047;let r=new Uint8Array(E),c=0;for(let h=0;h<E;h++)r[h]=this.evalProgramJunction(e,h),c++;for(let h=0;h<us;h++){const R=n>>h&1,u=r.length>>1,o=new Uint8Array(u);for(let i=0;i<u;i++)o[i]=w(R,r[i*2],r[i*2+1]),c+=4;r=o}return{out:r[0],junctionsEvaluated:c}}}class Ae{constructor(){this.rows=b,this.q=new Uint8Array(V),this.qb=new Uint8Array(V),this.sm=new Uint8Array(V),this.rm=new Uint8Array(V),this.lastAccessAddr=0,this.lastWasWrite=!1,this.reset()}reset(){this.q.fill(0),this.qb.fill(1),this.sm.fill(1),this.rm.fill(1),this.lastAccessAddr=0,this.lastWasWrite=!1}decodeAddress(e){const s=new Uint8Array(8),n=new Uint8Array(8);for(let o=0;o<8;o++)s[o]=e>>o&1,n[o]=D(s[o],s[o]);const r=(o,i)=>{const _=D(o,i);return D(_,_)},c=(o,i,_,l)=>r(r(o,i),r(_,l)),h=new Uint8Array(16);for(let o=0;o<16;o++)h[o]=c(o&8?s[3]:n[3],o&4?s[2]:n[2],o&2?s[1]:n[1],o&1?s[0]:n[0]);const R=new Uint8Array(15);for(let o=0;o<15;o++)R[o]=c(o&8?s[7]:n[7],o&4?s[6]:n[6],o&2?s[5]:n[5],o&1?s[4]:n[4]);const u=new Uint8Array(b);for(let o=0;o<b;o++)u[o]=r(R[o>>4],h[o&15]);return u}writeByte(e,s){const n=e&255;if(n>=b)return;this.lastAccessAddr=n,this.lastWasWrite=!0;const r=this.decodeAddress(n);let c=-1;for(let R=0;R<b;R++)D(D(r[R],1),D(r[R],1))===1&&(c=R);if(c<0)return;const h=c*8;for(let R=0;R<8;R++){const u=s>>R&1,o=h+R;for(let i=0;i<3;i++)this.sm[o]=D(u,1),this.rm[o]=D(this.sm[o],1),this.q[o]=D(this.sm[o],this.qb[o]),this.qb[o]=D(this.rm[o],this.q[o]);this.sm[o]=D(u,0),this.rm[o]=D(this.sm[o],0),this.q[o]=D(this.sm[o],this.qb[o]),this.qb[o]=D(this.rm[o],this.q[o])}}readByte(e){const s=e&255;if(s>=b)return 0;this.lastAccessAddr=s,this.lastWasWrite=!1;const n=s>>4,r=s&15;let c=0;for(let h=0;h<8;h++){let R=this.q[(n*16+r)*8+h];const u=this.q[(n*16+(r^1))*8+h],o=r&1;R=o===0?w(o,R,u):w(o,u,R);for(let i=1;i<4;i++){const _=r>>i&1;R=_===0?w(_,R,0):w(_,0,R)}for(let i=0;i<4;i++){const _=n>>i&1;R=_===0?w(_,R,0):w(_,0,R)}R&&(c|=1<<h)}return c}exportBytes(){const e=new Uint8Array(b);for(let s=0;s<b;s++){let n=0;const r=s*8;for(let c=0;c<8;c++)this.q[r+c]&&(n|=1<<c);e[s]=n}return e}verifyAllRamLatchesA10(){let e=0;for(let s=0;s<V;s++){const n=D(0,0),r=D(this.sm[s],0),c=D(this.sm[s],this.qb[s]),h=D(this.rm[s],this.q[s]);(this.sm[s]!==n||this.rm[s]!==r||this.q[s]!==c||this.qb[s]!==h||this.q[s]===this.qb[s])&&e++}return{latchJunctions:fe,mismatches:e,passed:e===0}}}const f={CONST0:0,CONST1:1,PHI1:2,PHI2:3,INSTR_BASE:4,MEM_IN_BASE:20,ROM_IN_BASE:28,COUNT:36};class De{constructor(){this.inAList=new Array(f.COUNT).fill(0),this.inBList=new Array(f.COUNT).fill(0),this.regionList=new Array(f.COUNT).fill(0),this.combOrderList=[],this.latchesList=[],this.curRegion=1}setRegion(e){this.curRegion=e}nand(e,s,n=!0){const r=this.inAList.length;return this.inAList.push(e),this.inBList.push(s),this.regionList.push(this.curRegion),n&&this.combOrderList.push(r),r}not(e){return this.nand(e,e)}and(e,s){return this.not(this.nand(e,s))}or(e,s){return this.nand(this.not(e),this.not(s))}xorA10(e,s){const n=this.nand(e,s),r=this.nand(e,n),c=this.nand(s,n);return{xor:this.nand(r,c),nandAB:n}}mux2(e,s,n,r){const c=this.nand(n,s),h=this.nand(r,e);return this.nand(c,h)}mux4(e,s,n,r,c,h,R,u){const o=this.mux2(e,s,c,h),i=this.mux2(e,s,R,u);return this.mux2(n,r,o,i)}allocLatch(e){const s=this.curRegion;this.curRegion=0;const n=this.inAList.length,r=this.nand(f.CONST0,f.PHI1,!1),c=this.nand(r,f.PHI1,!1),h=this.nand(r,n+3,!1),R=this.nand(c,h,!1),u=this.nand(h,f.PHI2,!1),o=this.nand(u,f.PHI2,!1),i=this.nand(u,n+7,!1),_=this.nand(o,i,!1);this.curRegion=s;const l={dIn:f.CONST0,sm:r,rm:c,qm:h,qmb:R,ss:u,rs:o,q:i,qb:_,group:e};return this.latchesList.push(l),l}wireLatchD(e,s){e.dIn=s,this.inAList[e.sm]=s}finalize(e){return{totalSignals:this.inAList.length,junctionCount:this.inAList.length-f.COUNT,inA:new Uint16Array(this.inAList),inB:new Uint16Array(this.inBList),combOrder:new Uint16Array(this.combOrderList),latches:this.latchesList,regionOf:new Uint8Array(this.regionList),...e}}}function Ie(){const t=new De,e=[0,1,2,3].map(()=>Array.from({length:8},()=>t.allocLatch("reg"))),s=Array.from({length:12},()=>t.allocLatch("pc")),n=[0,1,2,3].map(()=>Array.from({length:12},()=>t.allocLatch("stack"))),r=t.allocLatch("flag"),c=t.allocLatch("flag"),h=t.allocLatch("flag"),R=e.map(a=>a.map(d=>d.q)),u=s.map(a=>a.q),o=n.map(a=>a.map(d=>d.q)),i=a=>f.INSTR_BASE+a,_=a=>f.MEM_IN_BASE+a,l=a=>f.ROM_IN_BASE+a;t.setRegion(1);const S=i(12),g=i(13),p=i(14),x=i(15),m=t.not(S),O=t.not(g),k=t.not(p),F=t.not(x),X=i(10),Y=i(11),K=t.not(X),tt=t.not(Y),Dt=i(8),It=i(9),Ft=t.not(Dt),Nt=t.not(It),st=i(0),et=i(1),nt=i(2),As=i(3),rt=t.not(st),it=t.not(et),ot=t.not(nt),U=t.not(As),A=(a,d,P,M)=>t.and(t.and(a,d),t.and(P,M)),at=A(F,k,O,m),Ds=A(F,k,O,S),Qt=A(F,k,g,m),Is=A(F,k,g,S),St=A(F,p,O,m),Bt=A(F,p,O,S),Ht=A(F,p,g,m),gt=A(F,p,g,S),qt=A(x,k,O,m),Ss=A(x,k,O,S),Ct=A(x,k,g,m),Ut=A(x,k,g,S),Bs=A(x,p,O,m),Wt=A(x,p,O,S),gs=A(x,p,g,m),W=A(x,p,g,S),Mt=t.and(W,A(U,ot,it,rt)),ct=t.and(W,A(U,ot,it,st)),v=t.and(W,A(U,ot,et,rt)),$=t.and(W,A(U,ot,et,st)),vt=t.and(W,A(U,nt,it,rt)),$t=t.and(W,A(U,nt,it,st)),ht=t.and(W,A(U,nt,et,rt)),N=h.qb,Cs=Dt,Ms=It,Ts=Ft,bs=Nt,Ps=t.and(tt,K),Es=t.mux4(Cs,Ts,Ms,bs,r.q,r.qb,c.q,c.qb),Vt=t.and(t.and(gs,Ps),Es);t.setRegion(2);const B=[],Rt=[];for(let a=0;a<8;a++)B.push(t.mux4(X,K,Y,tt,R[0][a],R[1][a],R[2][a],R[3][a])),Rt.push(t.mux4(Dt,Ft,It,Nt,R[0][a],R[1][a],R[2][a],R[3][a]));const zt=t.or(Ct,Ut),ws=t.not(zt),Gt=[];for(let a=0;a<8;a++)Gt.push(t.mux2(zt,ws,i(a),Rt[a]));const Os=t.and(N,t.or(qt,Ct)),Js=t.and(N,t.or(Ss,Ut));t.setRegion(3);const Zt=t.or(Ht,gt),ys=t.not(Zt),Tt=t.or(t.or(Qt,gt),vt),ks=t.not(Tt),bt=[],jt=[],Xt=[],Yt=[],Kt=[];let Pt=Tt;for(let a=0;a<8;a++){const d=B[a],P=t.mux2(Zt,ys,Rt[a],i(a)),M=t.not(P),Ot=t.mux2(Tt,ks,P,M),Q=t.xorA10(d,Ot),ls=t.xorA10(Q.xor,Pt),ds=t.nand(Q.nandAB,ls.nandAB);bt.push(ls.xor),Kt.push(ds),Pt=ds;const ae=t.not(Q.nandAB);jt.push(ae),Xt.push(Q.xor),Yt.push(t.or(d,P))}const Fs=Pt,Ns=[B[1],B[2],B[3],B[4],B[5],B[6],B[7],f.CONST0],Qs=[f.CONST0,B[0],B[1],B[2],B[3],B[4],B[5],B[6]],Et=t.or(t.or(Ds,Qt),Ht),lt=t.or(t.or(Is,St),Bt),dt=t.or(qt,Ct),Hs=t.not(St),qs=t.not(Bt),Us=t.not(lt),Ws=t.not(at),vs=t.not(ct),ts=t.not(v),ss=t.not($),$s=t.not(dt),Vs=t.not(ht),pt=[];for(let a=0;a<8;a++){let d=t.mux2(St,Hs,jt[a],Xt[a]);d=t.mux2(Bt,qs,d,Yt[a]),d=t.mux2(lt,Us,bt[a],d),d=t.mux2(at,Ws,d,i(a)),d=t.mux2(ct,vs,d,Rt[a]),d=t.mux2(v,ts,d,Ns[a]),d=t.mux2($,ss,d,Qs[a]),d=t.mux2(dt,$s,d,_(a)),d=t.mux2(ht,Vs,d,l(a)),pt.push(d)}const ut=t.or(gt,vt),zs=t.not(ut),y=[];for(let a=0;a<8;a++)y.push(t.mux2(ut,zs,pt[a],bt[a]));const Gs=t.or(t.or(t.or(y[0],y[1]),t.or(y[2],y[3])),t.or(t.or(y[4],y[5]),t.or(y[6],y[7]))),Zs=t.not(Gs),es=t.and(N,t.or(t.or(t.or(at,Et),t.or(lt,ut)),t.or(t.or(dt,ht),t.or(ct,t.or(v,$))))),js=t.not(es);t.wireLatchD(r,t.mux2(es,js,r.q,Zs));const ns=t.and(N,t.or(t.or(Et,ut),t.or(v,$))),Xs=t.not(ns);let wt=t.mux2(v,ts,Fs,B[0]);wt=t.mux2($,ss,wt,B[7]),t.wireLatchD(c,t.mux2(ns,Xs,c.q,wt)),t.wireLatchD(h,t.or(h.q,$t));const Ys=t.and(N,t.or(t.or(t.or(at,Et),t.or(lt,dt)),t.or(t.or(ht,ct),t.or(v,$)))),Ks=[t.and(tt,K),t.and(tt,X),t.and(Y,K),t.and(Y,X)];for(let a=0;a<4;a++){const d=t.and(Ys,Ks[a]),P=t.not(d);for(let M=0;M<8;M++)t.wireLatchD(e[a][M],t.mux2(d,P,R[a][M],pt[M]))}t.setRegion(4);const _t=[];let rs=f.CONST1;for(let a=0;a<12;a++){const d=t.xorA10(u[a],rs);_t.push(d.xor),rs=t.not(d.nandAB)}const is=[];let os=f.CONST0;const te=i(7);for(let a=0;a<12;a++){const d=a<8?i(a):te,P=t.xorA10(_t[a],d),M=t.xorA10(P.xor,os);is.push(M.xor),os=t.nand(P.nandAB,M.nandAB)}const as=t.or(Bs,Wt),se=t.not(as),ee=t.not(Vt),ne=t.not(Mt),cs=t.and(N,t.not($t)),re=t.not(cs);for(let a=0;a<12;a++){let d=t.mux2(Vt,ee,_t[a],is[a]);d=t.mux2(as,se,d,i(a)),d=t.mux2(Mt,ne,d,o[0][a]),t.wireLatchD(s[a],t.mux2(cs,re,u[a],d))}const hs=t.and(N,Wt),Rs=t.and(N,Mt),ie=t.not(hs),oe=t.not(Rs);for(let a=0;a<4;a++)for(let d=0;d<12;d++){const P=o[a][d],M=a===0?_t[d]:o[a-1][d],Ot=a<3?o[a+1][d]:f.CONST0;let Q=t.mux2(hs,ie,P,M);Q=t.mux2(Rs,oe,Q,Ot),t.wireLatchD(n[a][d],Q)}return t.finalize({regQ:R,pcQ:u,stackQ:o,flagZ:r.q,flagC:c.q,flagHalt:h.q,memAddrWires:Gt,memDataWires:B,memReadEnWire:Os,memWriteEnWire:Js,aluOutWires:pt,aluCarryWires:Kt})}const At=Ie();class Se{constructor(e,s=At){this.cycles=0,this.lastFetchedWord=0,this.net=s,this.bus=he(e),this.romU11=new Le(this.bus.rom),this.ramJunctions=new Ae,this.signals=new Uint8Array(s.totalSignals),this.pressures=new Float32Array(s.totalSignals),this.reset()}reset(){this.signals.fill(0),this.pressures.fill(0),this.signals[f.CONST0]=0,this.signals[f.CONST1]=1,this.signals[f.PHI1]=0,this.signals[f.PHI2]=0,this.bus.ram.fill(0),this.ramJunctions.reset(),this.bus.rxQueue.length=0,this.bus.txBuffer.length=0,this.bus.progAddr=0,this.bus.progHi=0,this.cycles=0,this.lastFetchedWord=0;for(let e=0;e<this.net.latches.length;e++){const s=this.net.latches[e];this.signals[s.sm]=1,this.signals[s.rm]=1,this.signals[s.qm]=0,this.signals[s.qmb]=1,this.signals[s.ss]=1,this.signals[s.rs]=1,this.signals[s.q]=0,this.signals[s.qb]=1}this.driveExternalWires(!1),this.evalCombinational(),this.settleLatches(0,0)}readBits(e){let s=0;for(let n=0;n<e.length;n++)this.signals[e[n]]&&(s|=1<<n);return s}writeExternalBits(e,s,n){for(let r=0;r<s;r++)this.signals[e+r]=n>>r&1}fetchWordJunction(e){const s=e&4095;return s<E?this.romU11.readWord(s):s>=Lt&&s<Lt+xs?this.bus.progRam[s-Lt]:61445}evalOne(e){const s=this.signals[this.net.inA[e]],n=this.signals[this.net.inB[e]],r=(s+n)/3;this.pressures[e]=r,this.signals[e]=r<.5?1:0}evalCombinational(){const e=this.net.combOrder,s=this.net.inA,n=this.net.inB,r=this.signals,c=this.pressures;for(let h=0;h<e.length;h++){const R=e[h],u=(r[s[R]]+r[n[R]])/3;c[R]=u,r[R]=u<.5?1:0}}settleLatches(e,s){this.signals[f.PHI1]=e,this.signals[f.PHI2]=s;const n=this.net.latches;for(let r=0;r<3;r++)for(let c=0;c<n.length;c++){const h=n[c];this.evalOne(h.sm),this.evalOne(h.rm),this.evalOne(h.qm),this.evalOne(h.qmb),this.evalOne(h.ss),this.evalOne(h.rs),this.evalOne(h.q),this.evalOne(h.qb)}}driveExternalWires(e){const s=this.readBits(this.net.pcQ),n=this.fetchWordJunction(s);this.lastFetchedWord=n,this.writeExternalBits(f.INSTR_BASE,16,n);const r=this.readBits(this.net.regQ[2]),c=this.readBits(this.net.regQ[3]),h=this.fetchWordJunction((r&15)<<8|c)&255;this.writeExternalBits(f.ROM_IN_BASE,8,h),this.evalCombinational();const R=this.readBits(this.net.memAddrWires),u=this.signals[this.net.memReadEnWire]===1;let o=0;u&&(R<b?o=this.ramJunctions.readByte(R):o=Re(this.bus,R,e)),this.writeExternalBits(f.MEM_IN_BASE,8,o)}stepCycle(){if(!this.signals[this.net.flagHalt]){if(this.driveExternalWires(!0),this.evalCombinational(),this.signals[this.net.memWriteEnWire]===1){const e=this.readBits(this.net.memAddrWires),s=this.readBits(this.net.memDataWires);e<b?this.ramJunctions.writeByte(e,s):le(this.bus,e,s)}this.settleLatches(1,0),this.settleLatches(0,0),this.settleLatches(0,1),this.settleLatches(0,0),this.cycles++}}verifyAllJunctionsA10(){this.driveExternalWires(!1),this.evalCombinational(),this.settleLatches(0,0);let e=0,s=0;for(let r=f.COUNT;r<this.net.totalSignals;r++){const c=this.signals[this.net.inA[r]],h=this.signals[this.net.inB[r]],R=(c+h)/3,u=R<.5?1:0,o=Math.abs(this.pressures[r]-R);o>e&&(e=o),this.signals[r]!==u&&s++}const n=this.ramJunctions.verifyAllRamLatchesA10();return{junctionCount:this.net.junctionCount+n.latchJunctions,maxPressureErr:e,mismatches:s,ramLatchMismatches:n.mismatches,passed:s===0&&n.passed&&e<1e-6}}snapshot(){return{regs:[this.readBits(this.net.regQ[0]),this.readBits(this.net.regQ[1]),this.readBits(this.net.regQ[2]),this.readBits(this.net.regQ[3])],pc:this.readBits(this.net.pcQ),stack:[this.readBits(this.net.stackQ[0]),this.readBits(this.net.stackQ[1]),this.readBits(this.net.stackQ[2]),this.readBits(this.net.stackQ[3])],z:this.signals[this.net.flagZ],c:this.signals[this.net.flagC],halt:this.signals[this.net.flagHalt],ram:this.ramJunctions.exportBytes(),cycles:this.cycles}}}const I=new Se(xe,At);let G="",Ls=!0,yt=!0;I.bus.onTxByte=t=>{G+=String.fromCharCode(t)};function Z(){G.length>0&&(self.postMessage({type:"tx",text:G}),G="")}function j(){const t=At.junctionCount,e=new Uint8Array(t),s=new Float32Array(t);for(let c=0;c<t;c++)e[c]=I.signals[f.COUNT+c],s[c]=I.pressures[f.COUNT+c];const n=I.snapshot(),r=new Uint8Array(n.ram);self.postMessage({type:"telemetry",regs:n.regs,pc:n.pc,z:n.z,c:n.c,halt:n.halt,cycles:n.cycles,junctionCount:t,romFetchAddr:I.romU11.lastFetchAddr,fetchedWord:I.lastFetchedWord,ramAccessAddr:I.ramJunctions.lastAccessAddr,ramWasWrite:I.ramJunctions.lastWasWrite,bits:e,pressures:s,ramBytes:r},[e.buffer,s.buffer,r.buffer]),yt=!1}for(let t=0;t<600;t++)I.stepCycle();Z();j();let _s=0;setInterval(()=>{if(!Ls)return;const t=I.bus.rxQueue.length>0||G.length>0,e=t?1200:120;for(let s=0;s<e&&(I.stepCycle(),!I.signals[At.flagHalt]);s++);Z(),yt=!0,_s++,yt&&(t||_s%2===0)&&j()},16);self.onmessage=t=>{const e=t.data;if(e.type==="rx"){for(let s=0;s<e.text.length;s++)I.bus.rxQueue.push(e.text.charCodeAt(s)&255);for(let s=0;s<1600&&(I.stepCycle(),!(I.bus.rxQueue.length===0&&s>400));s++);Z(),j()}else if(e.type==="runAsm")try{const s=e.source.split(";").map(h=>h.trim()).filter(h=>h.length>0).join(`
`),{words:n}=ms(s,Lt),c=`run ${Array.from(n).map(h=>h.toString(16).toUpperCase().padStart(4,"0")).join(" ")}
`;for(let h=0;h<c.length;h++)I.bus.rxQueue.push(c.charCodeAt(h)&255);for(let h=0;h<6e3&&(I.stepCycle(),!(I.bus.rxQueue.length===0&&h>1200));h++);Z(),j()}catch(s){self.postMessage({type:"tx",text:`
asm err: ${s instanceof Error?s.message:String(s)}
> `})}else if(e.type==="reset"){I.reset();for(let s=0;s<600;s++)I.stepCycle();self.postMessage({type:"clear"}),Z(),j()}else e.type==="setRunning"&&(Ls=e.running)};
